// Editor only. Keep foot IK on the stationary part of a paired locomotion controller.
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public static class StanceHandoff
{
    static readonly string[] Axes = { "VelocityX", "VelocityZ" };

    [MenuItem("Tools/VRC AI/Copy controller for stationary foot IK")]
    static void CopySelected()
    {
        var source = Selection.activeObject as AnimatorController;
        if (!source) throw new InvalidOperationException("Select a locomotion .controller under Assets.");
        var path = AssetDatabase.GetAssetPath(source);
        var copy = CreateCopy(source, AssetDatabase.GenerateUniqueAssetPath(
            Path.ChangeExtension(path, null) + " Stationary IK.controller"));
        Selection.activeObject = copy;
        EditorGUIUtility.PingObject(copy);
    }

    public static AnimatorController CreateCopy(AnimatorController source, string path)
    {
        var original = AssetDatabase.GetAssetPath(source);
        if (!original.StartsWith("Assets/", StringComparison.Ordinal) || !original.EndsWith(".controller") ||
            !path.StartsWith("Assets/", StringComparison.Ordinal) || !path.EndsWith(".controller") ||
            path.Contains("..") || File.Exists(path))
            throw new InvalidOperationException("Use a saved controller and a new asset path under Assets.");
        if (!AssetDatabase.CopyAsset(original, path)) throw new IOException("Cannot copy " + original);
        try {
            var copy = AssetDatabase.LoadAssetAtPath<AnimatorController>(path);
            Separate(copy, path);
            EditorUtility.SetDirty(copy);
            AssetDatabase.SaveAssetIfDirty(copy);
            return copy;
        }
        catch {
            AssetDatabase.DeleteAsset(path);
            throw;
        }
    }

    static void Separate(AnimatorController controller, string path)
    {
        if (Axes.Except(controller.parameters.Where(p => p.type == AnimatorControllerParameterType.Float)
            .Select(p => p.name)).Any()) throw new InvalidOperationException("Expected VelocityX and VelocityZ floats.");
        var states = controller.layers[0].stateMachine.states.Select(s => s.state).ToArray();
        var pairs = (from unlocked in states where !unlocked.iKOnFeet && unlocked.motion is BlendTree
                     from pin in states where pin.iKOnFeet && pin.motion is BlendTree
                     where unlocked.transitions.Any(t => t.destinationState == pin)
                        && pin.transitions.Any(t => t.destinationState == unlocked)
                     select new { unlocked, pin }).ToArray();
        if (pairs.Length != 1) throw new InvalidOperationException("Expected exactly one paired walking and foot IK state.");
        var free = pairs[0].unlocked;
        var held = pairs[0].pin;
        var enter = free.transitions.Where(t => t.destinationState == held).ToArray();
        var leave = held.transitions.Where(t => t.destinationState == free).ToArray();
        if (new UnityEngine.Object[] { free, held }.Concat(enter).Concat(leave)
            .Any(a => AssetDatabase.GetAssetPath(a) != path))
            throw new InvalidOperationException("The paired states and transitions must belong to this controller.");
        if (enter.Concat(leave).SelectMany(t => t.conditions).Any(c => Axes.Contains(c.parameter)))
            throw new InvalidOperationException("The pair already has velocity conditions.");

        // Unity can solve foot IK throughout a crossfade, even on the state with IK off.
        // Keep a stationary pose on BOTH sides of that fade. No stride clip can enter it.
        var machine = controller.layers[0].stateMachine;
        if (free.behaviours.Length > 0 || free.timeParameterActive || held.timeParameterActive)
            throw new InvalidOperationException("This tool expects a pose pair without scripted walking behaviour.");
        var walk = machine.AddState("Free locomotion");
        EditorUtility.CopySerialized(free, walk);
        walk.name = "Free locomotion";
        walk.transitions = free.transitions.Where(t => t.destinationState != held).ToArray();
        free.motion = Stationary((BlendTree)free.motion, path, out float freeSpeed);
        free.speed *= freeSpeed;
        held.motion = Stationary((BlendTree)held.motion, path, out float heldSpeed);
        held.speed *= heldSpeed;

        // Each client gates the handoff on its own motion, independent of network timing.
        foreach (var t in enter) AtRest(t);
        // An interruptible release can go back to IK mid-fade. Preserve that for
        // stationary poses, but make a walk wait for a complete, IK-free sample.
        var unlockedPose = machine.AddState("Release feet");
        unlockedPose.motion = free.motion;
        unlockedPose.speed = free.speed;
        unlockedPose.writeDefaultValues = free.writeDefaultValues;
        // Reuse the same stationary foot targets on the way back. If a held
        // pose still needs IK, restore it directly without a frame of free legs.
        unlockedPose.transitions = enter.Where(t => !t.hasExitTime).ToArray();
        AtRest(Fade(unlockedPose, free, .02f));
        AtRest(Fade(walk, unlockedPose, .06f));
        foreach (string axis in Axes) {
            foreach (var sign in new[] { -1, 1 }) {
                var mode = sign < 0 ? AnimatorConditionMode.Less : AnimatorConditionMode.Greater;
                // Movement may arrive before the observer has finished rising.
                // Ease out of planted IK for one pose response before the first stride.
                Fade(held, unlockedPose, .10f).AddCondition(mode, sign * .06f, axis);
                Fade(free, unlockedPose, .05f).AddCondition(mode, sign * .06f, axis);
                // The velocity may already be high when the stride joins. Blend
                // its first step in gradually. A short tap can still return to rest.
                Fade(unlockedPose, walk, .15f).AddCondition(mode, 0f, axis);
            }
        }
        foreach (var state in new[] { free, held, unlockedPose, walk }) EditorUtility.SetDirty(state);
        EditorUtility.SetDirty(machine);
    }

    static void AtRest(AnimatorStateTransition t)
    {
        foreach (string axis in Axes) {
            t.AddCondition(AnimatorConditionMode.Greater, -.025f, axis);
            t.AddCondition(AnimatorConditionMode.Less, .025f, axis);
        }
        EditorUtility.SetDirty(t);
    }

    static AnimatorStateTransition Fade(AnimatorState from, AnimatorState to, float seconds)
    {
        var t = from.AddTransition(to);
        t.hasExitTime = false;
        t.hasFixedDuration = true;
        t.duration = seconds;
        return t;
    }

    static Motion Stationary(BlendTree tree, string path, out float speed)
    {
        if (tree && tree.blendType == BlendTreeType.FreeformDirectional2D
            && tree.blendParameter == Axes[0] && tree.blendParameterY == Axes[1]) {
            var idle = tree.children.Where(c => c.position == Vector2.zero).ToArray();
            if (idle.Length == 1 && idle[0].motion && !idle[0].mirror && idle[0].cycleOffset == 0f) {
                speed = idle[0].timeScale;
                return idle[0].motion;
            }
        }
        if (tree && tree.blendType == BlendTreeType.Simple1D && tree.children.Length == 2 &&
            tree.children.All(c => c.motion is BlendTree b && b.blendType == BlendTreeType.FreeformDirectional2D)) {
            var onlyIdle = new BlendTree();
            EditorUtility.CopySerialized(tree, onlyIdle);
            onlyIdle.name = "Stationary " + tree.name;
            onlyIdle.hideFlags = HideFlags.HideInHierarchy;
            AssetDatabase.AddObjectToAsset(onlyIdle, path);
            var children = onlyIdle.children;
            for (int i = 0; i < children.Length; ++i) {
                children[i].motion = Stationary((BlendTree)children[i].motion, path, out float scale);
                children[i].timeScale *= scale;
            }
            speed = 1f;
            onlyIdle.children = children;
            return onlyIdle;
        }
        throw new InvalidOperationException("Expected a VelocityX/Z directional tree with one stationary pose per branch.");
    }
}
