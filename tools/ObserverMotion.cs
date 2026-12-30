// Put this file under Assets/Editor. It edits only a new controller asset.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public sealed class ObserverMotion
{
    const string Marker = "__VRCObserver_";
    const float Period = 64f;
    const float Response = 0.05f; // Seconds per stage. Both stages use the same elapsed time.
    readonly AnimatorController controller;
    readonly string prefix;
    string One => prefix + "One";
    string Gate => prefix + "Remote";
    string Alpha => prefix + "Alpha";
    string Delta => prefix + "Delta";

    [MenuItem("Tools/VRC AI/Copy controller for observers")]
    static void CopySelected()
    {
        var source = Selection.activeObject as AnimatorController;
        if (!source) throw new InvalidOperationException("Select a .controller in the Project window.");
        var file = EditorUtility.OpenFilePanel("One normalized Float parameter per line", "", "txt");
        if (file.Length == 0) return;
        var copy = CreateCopy(source, File.ReadAllLines(file));
        Selection.activeObject = copy;
        EditorGUIUtility.PingObject(copy);
    }

    public static AnimatorController CreateCopy(AnimatorController source, string[] axes)
    {
        var original = AssetDatabase.GetAssetPath(source);
        if (!original.StartsWith("Assets/", StringComparison.Ordinal) || !original.EndsWith(".controller"))
            throw new InvalidOperationException("Select a saved controller in Assets.");
        var parameters = source.parameters;
        if (parameters.Any(p => p.name.StartsWith(Marker, StringComparison.Ordinal)))
            throw new InvalidOperationException("This controller already has an observer layer.");
        if (parameters.Any(p => p.name == "IsLocal" && p.type != AnimatorControllerParameterType.Bool))
            throw new InvalidOperationException("IsLocal must be a Bool.");
        axes = axes.Select(k => k.Trim()).Where(k => k.Length != 0).ToArray();
        var travel = new Dictionary<string, Vector2[]>();
        for (int i = 0; i < axes.Length; ++i) {
            var parts = axes[i].Split(new[] { " | " }, 2, StringSplitOptions.None);
            if (parts.Length == 1 || parameters.Any(p => p.name == axes[i])) continue;
            axes[i] = parts[0].Trim();
            travel.Add(axes[i], ParseTravel(parts[1]));
        }
        var floats = parameters.Where(p => p.type == AnimatorControllerParameterType.Float && p.defaultFloat == 0)
            .Select(p => p.name);
        if (axes.Length == 0 || axes.Distinct().Count() != axes.Length || axes.Except(floats).Any())
            throw new InvalidOperationException("Select distinct normalized Float axes with zero as their default.");

        var path = AssetDatabase.GenerateUniqueAssetPath(Path.ChangeExtension(original, null) + " Observer.controller");
        if (!AssetDatabase.CopyAsset(original, path)) throw new IOException("Cannot copy " + original);
        try {
            var copy = AssetDatabase.LoadAssetAtPath<AnimatorController>(path);
            new ObserverMotion(copy, path).Build(axes, travel);
            EditorUtility.SetDirty(copy);
            AssetDatabase.SaveAssetIfDirty(copy);
            return copy;
        }
        catch {
            AssetDatabase.DeleteAsset(path);
            throw;
        }
    }

    // Optional measured travel, e.g. "Drop | 0:0 0.25:2 1:22". Keep the original
    // parameter at the boundary. Only the observer's internal coordinate changes.
    static Vector2[] ParseTravel(string text)
    {
        var points = new List<Vector2>();
        foreach (var pair in text.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries)) {
            var fields = pair.Split(':');
            if (fields.Length != 2 ||
                !float.TryParse(fields[0], NumberStyles.Float, CultureInfo.InvariantCulture, out float x) ||
                !float.TryParse(fields[1], NumberStyles.Float, CultureInfo.InvariantCulture, out float y) ||
                !float.IsFinite(x) || !float.IsFinite(y) ||
                (points.Count == 0 ? x != 0 || y != 0 : x <= points.Last().x || y <= points.Last().y))
                throw new InvalidOperationException("Expected increasing axis:distance pairs from 0:0. Check " + text);
            points.Add(new Vector2(x, y));
        }
        if (points.Count < 3 || points.Last().x != 1)
            throw new InvalidOperationException("Measured travel needs an intermediate point and must end at axis 1.");
        float length = points.Last().y;
        return points.Select(p => new Vector2(p.x, p.y / length)).ToArray();
    }

    ObserverMotion(AnimatorController copy, string path)
    {
        controller = copy;
        // Playable layers can share parameter names. Each copy needs its own independent history.
        prefix = Marker + AssetDatabase.AssetPathToGUID(path) + "_";
    }

    T Add<T>(T item) where T : UnityEngine.Object
    {
        item.hideFlags = HideFlags.HideInHierarchy;
        AssetDatabase.AddObjectToAsset(item, controller);
        return item;
    }

    void Float(string name, float value = 0)
    {
        controller.AddParameter(new AnimatorControllerParameter {
            name = name, type = AnimatorControllerParameterType.Float, defaultFloat = value
        });
    }

    AnimationClip Constant(string key, float value)
    {
        var clip = Add(new AnimationClip { name = key + " " + value });
        clip.SetCurve("", typeof(Animator), key, AnimationCurve.Constant(0, 1, value));
        return clip;
    }

    BlendTree Blend(string driver, params (float threshold, Motion motion)[] values)
    {
        var tree = Add(new BlendTree {
            name = driver, blendType = BlendTreeType.Simple1D, blendParameter = driver, useAutomaticThresholds = false
        });
        foreach (var value in values) tree.AddChild(value.motion, value.threshold);
        return tree;
    }

    BlendTree Sum(string name, params (Motion motion, string weight)[] items)
    {
        var tree = Add(new BlendTree { name = name, blendType = BlendTreeType.Direct, blendParameter = One });
        tree.children = items.Select(p => new ChildMotion {
            motion = p.motion, timeScale = 1, directBlendParameter = p.weight
        }).ToArray();
        return tree;
    }

    // Only pose trees read filtered values. Keep transitions, IK, tracking control and local
    // animation on the original parameters. Do not mutate shared clips or external trees.
    void Route(string[] axes, string[] outputs, Dictionary<string, Vector2[]> travel)
    {
        var drivers = axes.Select((key, i) => (key, i)).ToDictionary(p => p.key, p => outputs[p.i]);
        var measured = travel.Keys.Select((key, i) => (key, i)).ToDictionary(p => p.key, p => outputs[axes.Length + p.i]);
        var used = new HashSet<string>();
        var matched = new HashSet<string>();
        var clones = new Dictionary<BlendTree, Motion>();
        Motion Rewrite(Motion motion)
        {
            if (!(motion is BlendTree tree)) return motion;
            if (clones.TryGetValue(tree, out var known)) return known;
            var children = tree.children;
            bool changed = drivers.TryGetValue(tree.blendParameter, out var driver);
            if (tree.blendType != BlendTreeType.Simple1D &&
                (changed || drivers.ContainsKey(tree.blendParameterY) ||
                 children.Any(ch => drivers.ContainsKey(ch.directBlendParameter))))
                throw new InvalidOperationException("Only Simple 1D pose axes are supported. Check " + tree.name);
            for (int i = 0; i < children.Length; ++i) {
                var child = Rewrite(children[i].motion);
                if (child == children[i].motion) continue;
                children[i].motion = child;
                changed = true;
            }
            if (!changed) return clones[tree] = tree;
            var clone = new BlendTree();
            EditorUtility.CopySerialized(tree, clone);
            Add(clone);
            clone.name = "Observer " + tree.name;
            // A second tree can use the same axis for an unrelated pose.
            // Convert only a tree whose stops match the measured motion.
            if (driver != null && travel.TryGetValue(tree.blendParameter, out var points) &&
                children.Select(ch => ch.threshold).SequenceEqual(points.Select(p => p.x))) {
                matched.Add(tree.blendParameter);
                driver = measured[tree.blendParameter];
                clone.useAutomaticThresholds = false;
                for (int i = 0; i < children.Length; ++i) children[i].threshold = points[i].y;
            }
            clone.children = children;
            if (driver != null) {
                used.Add(tree.blendParameter);
                clone.blendParameter = driver;
            }
            return clones[tree] = clone;
        }

        var roots = new Dictionary<Motion, Motion>();
        var assets = AssetDatabase.LoadAllAssetsAtPath(AssetDatabase.GetAssetPath(controller));
        foreach (var state in assets.OfType<AnimatorState>()) {
            if (!(state.motion is BlendTree root)) continue;
            var remote = Rewrite(root);
            if (remote == root) continue;
            if (!roots.TryGetValue(root, out var pair))
                roots[root] = pair = Blend(Gate, (0, root), (1, remote));
            state.motion = pair;
            EditorUtility.SetDirty(state);
        }
        if (matched.Count != travel.Count)
            throw new InvalidOperationException("No matching 1D stops for " + string.Join(", ", travel.Keys.Except(matched)));
        if (used.Count != drivers.Count)
            throw new InvalidOperationException("Axes missing from pose trees: " + string.Join(", ", drivers.Keys.Except(used)));
    }

    AnimatorStateMachine Layer(string name)
    {
        var machine = Add(new AnimatorStateMachine { name = name });
        controller.AddLayer(new AnimatorControllerLayer {
            name = name, defaultWeight = 1, stateMachine = machine, syncedLayerIndex = -1
        });
        return machine;
    }

    // A separate looping clip measures frame time independently of the pose clip lengths.
    // The two ramps treat a clock wrap exactly like an ordinary frame. Limit the weight
    // after a long frame so that one hitch cannot snap every limb directly to the target.
    BlendTree TimedUpdate(Motion pose)
    {
        string now = prefix + "Now", last = prefix + "Last";
        Float(now);
        Float(last);
        Float(Delta);
        Float(Alpha);
        var clock = Add(new AnimationClip { name = "Observer time" });
        clock.SetCurve("", typeof(Animator), now, AnimationCurve.Linear(0, 0, Period, Period));
        var settings = AnimationUtility.GetAnimationClipSettings(clock);
        settings.loopTime = true;
        AnimationUtility.SetAnimationClipSettings(clock, settings);
        var timer = Layer(prefix + "Clock").AddState("Clock");
        timer.motion = clock;
        timer.writeDefaultValues = true;

        var read = Constant(Delta, 1);
        read.SetCurve("", typeof(Animator), last, AnimationCurve.Constant(0, 1, 1));
        const float cap = .8f;
        var zero = Constant(Alpha, 0);
        var max = Constant(Alpha, cap);
        var weight = Blend(Delta, (-Period, zero), (-Period + cap * Response, max),
                           (-Period / 2, max), (0, zero), (cap * Response, max));
        return Sum("Observer pose", (read, now), (Constant(Delta, -1), last),
                   (weight, One), (pose, One), (Constant(Gate, 1), One));
    }

    void Build(string[] axes, Dictionary<string, Vector2[]> travel)
    {
        // Some hosts initialize the graph before populating built-in parameters.
        // Use the original motion until the host actually selects the remote path.
        if (!controller.parameters.Any(p => p.name == "IsLocal"))
            controller.AddParameter(new AnimatorControllerParameter {
                name = "IsLocal", type = AnimatorControllerParameterType.Bool, defaultBool = true
            });
        Float(One, 1);
        Float(Gate);
        // The distance readers run in parallel with the other axes, including on the first frame.
        var sources = axes.Concat(travel.Keys).ToArray();
        var first = sources.Select((_, i) => prefix + "First" + i).ToArray();
        var final = sources.Select((_, i) => prefix + "Pose" + i).ToArray();
        var outputs = first.Concat(final).ToArray();
        foreach (var key in outputs) Float(key);
        Route(axes, final, travel);

        Motion Input(string key, int i, Func<float, Motion> sample)
        {
            if (i < axes.Length || i >= sources.Length || key != sources[i])
                return Blend(key, (-1, sample(-1)), (1, sample(1)));
            return Blend(key, travel[key].Select(p => (p.x, sample(p.y))).ToArray());
        }

        // Two cascaded updates. The second stage follows the previous first-stage value
        // so a new sample changes the velocity progressively, even at a direction change.
        var low = outputs.Select(k => Constant(k, -1)).ToArray();
        var high = outputs.Select(k => Constant(k, 1)).ToArray();
        AnimationClip Value(int i, float x) => x == -1 ? low[i] : x == 1 ? high[i] : Constant(outputs[i], x);
        Motion Read(string name, IEnumerable<string> inputs) => Sum(name,
            inputs.Select((key, i) => (Input(key, i, x => Value(i, x)), One)).ToArray());
        var pose = Blend(Alpha, (0, Read("Previous", outputs)), (1, Read("Target", sources.Concat(first))));
        var update = TimedUpdate(pose);
        var machine = Layer(prefix + "Display");
        var local = machine.AddState("Local", new Vector3(300, 80));
        var seed = machine.AddState("Start from current pose", new Vector3(300, 180));
        var remote = machine.AddState("Observer", new Vector3(300, 280));
        local.motion = Constant(Gate, 0);
        remote.motion = update;
        // A player can appear already holding a pose. Seed both stages before switching
        // the display, or the first remote frame would pull the limbs back to zero.
        Motion Initial(int i, float value)
        {
            var clip = Constant(first[i], value);
            clip.SetCurve("", typeof(Animator), final[i], AnimationCurve.Constant(0, 1, value));
            return clip;
        }
        seed.motion = Sum("Current pose", sources.Select((key, i) =>
            (Input(key, i, x => Initial(i, x)), One)).ToArray());
        local.writeDefaultValues = seed.writeDefaultValues = remote.writeDefaultValues = true;
        machine.defaultState = local;
        var start = local.AddTransition(seed);
        var cancel = seed.AddTransition(local);
        var ready = seed.AddTransition(remote);
        var stop = remote.AddTransition(local);
        foreach (var transition in new[] { start, cancel, ready, stop }) {
            transition.hasExitTime = transition == ready;
            // The host can evaluate at time zero before filling the parameters.
            // Keep displaying the live pose while seeding on the first rendered frames.
            transition.exitTime = Response;
            transition.duration = 0;
            transition.hasFixedDuration = true;
        }
        start.AddCondition(AnimatorConditionMode.IfNot, 0, "IsLocal");
        cancel.AddCondition(AnimatorConditionMode.If, 0, "IsLocal");
        stop.AddCondition(AnimatorConditionMode.If, 0, "IsLocal");
    }
}
