// Put this file under Assets/Editor. Select the humanoid, then use Tools / VRC AI.
// Samples a temporary instance only. No scene, avatar, controller or clip is saved.
using System;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

public static class MeasureArms
{
    const int N = 9;
    static readonly string[] Sides = { "Left", "Right" };
    static readonly string[] Bones = { "Shoulder", "UpperArm", "LowerArm", "Hand",
        "MiddleProximal", "IndexProximal", "LittleProximal" };

    [MenuItem("Tools/VRC AI/Measure arms")]
    static void Measure()
    {
        var source = Selection.activeGameObject;
        if (!source || !source.GetComponent<Animator>())
            throw new InvalidOperationException("Select a humanoid with an Animator.");
        var path = EditorUtility.OpenFilePanel("Select arm-axes.txt", "", "txt");
        if (path.Length == 0) return;
        var controllerPath = EditorUtility.OpenFilePanel("Arm controller", Application.dataPath, "controller");
        if (controllerPath.Length == 0) return;
        var controller = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>(
            FileUtil.GetProjectRelativePath(controllerPath));
        if (!controller) throw new InvalidOperationException("Choose a controller from this project.");
        Sample(source, controller, path);
        Debug.Log("Arm samples saved beside " + path);
    }

    public static void Sample(GameObject source, RuntimeAnimatorController controller, string axesPath)
    {
        var axes = File.ReadAllLines(axesPath);
        var folder = Path.GetDirectoryName(axesPath);
        var copy = Object.Instantiate(source, Vector3.zero, Quaternion.identity);
        try {
            copy.hideFlags = HideFlags.HideAndDontSave;
            copy.SetActive(true);
            var a = copy.GetComponent<Animator>();
            a.enabled = true;
            a.runtimeAnimatorController = controller;
            a.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            a.applyRootMotion = false;
            a.Rebind();
            a.Update(0);
            var parameters = a.parameters.ToDictionary(p => p.name, p => p.type);
            if (!a.isHuman || axes.Length != 12 || axes.Any(key =>
                !parameters.TryGetValue(key, out var t) || t != AnimatorControllerParameterType.Float))
                throw new InvalidOperationException("Check the humanoid and all 12 float parameters.");
            if (parameters.ContainsKey("Grounded")) a.SetBool("Grounded", true);
            if (parameters.ContainsKey("Upright")) a.SetFloat("Upright", 1);
            if (parameters.ContainsKey("TrackingType")) a.SetInteger("TrackingType", 1);
            foreach (var key in axes) a.SetFloat(key, 0);
            void Tick(int n) { for (int i = 0; i < n; i++) a.Update(1f / 60); }
            Tick(50);
            Transform Bone(string name) => a.GetBoneTransform((HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), name))
                ?? throw new InvalidOperationException("Missing humanoid bone " + name);
            var chest = Bone("Chest");
            var rest = Quaternion.Inverse(copy.transform.rotation) * chest.rotation;
            var arms = Sides.Select(side => Bones.Select(b => Bone(side + b)).ToArray()).ToArray();
            WriteHead(folder, a, chest, rest * Quaternion.Inverse(chest.rotation));
            using (var surface = File.CreateText(Path.Combine(folder, "arm-surfaces.csv"))) {
                for (int i = 0; i < 2; i++) WriteSurface(surface, copy, arms[i][3], i);
            }
            var random = new System.Random(503);
            using (var file = File.CreateText(Path.Combine(folder, "arm-grid.csv"))) {
                foreach (var axis in axes) file.WriteLine("# " + axis);
                // A rig may straighten the elbow progressively as the upper arm
                // rises. Sampling lift independently of bend captures that change.
                int count = N * N * N * N;
                for (int row = 0; row < count + 350; row++) {
                    float Scale(int j) => (j % N) * 2f / (N - 1) - 1;
                    float Unit(int j) => (j % N) / (float)(N - 1);
                    float[] grid = { Unit(row/N/N/N), Unit(row/N/N), Scale(row/N), Scale(row/N), Scale(row), Scale(row) };
                    var x = new float[2, 6];
                    // Independent check poses expose swapped sides and coupled axes.
                    for (int s = 0; s < 2; s++) for (int j = 0; j < 6; j++) {
                        x[s,j] = row < count ? grid[j] :
                            (float)(j < 2 ? random.NextDouble() : random.NextDouble()*2-1);
                        a.SetFloat(axes[6*s+j], x[s,j]);
                    }
                    // Settle tracking changes at rest, and validate random poses
                    // against fully settled animation even on a slow controller.
                    Tick(row >= count || grid.All(v => v == 0) ? 42 : 2);
                    if (Enumerable.Range(0, a.layerCount).Any(a.IsInTransition)) Tick(42);
                    var frame = rest * Quaternion.Inverse(chest.rotation);
                    for (int s = 0; s < 2; s++) {
                        var values = Enumerable.Range(0, 6).Select(j => x[s,j]).ToList();
                        foreach (var bone in arms[s]) {
                            var v = frame * (bone.position - chest.position);
                            var q = frame * bone.rotation;
                            values.AddRange(new[] {v.x, v.y, v.z, q.x, q.y, q.z, q.w});
                        }
                        file.WriteLine(string.Join(",", values.Select(v => v.ToString("G8", CultureInfo.InvariantCulture))));
                    }
                }
            }
        } finally {
            Object.DestroyImmediate(copy);
        }
    }

    static void WriteHead(string folder, Animator a, Transform chest, Quaternion frame)
    {
        // Stay in the same neutral chest frame as the arm samples. Head is a
        // joint near the base of the skull, not the top of the visible head.
        using var file = File.CreateText(Path.Combine(folder, "arm-head.csv"));
        var head = a.GetBoneTransform(HumanBodyBones.Head);
        if (!head) return;
        var points = Array.Empty<Vector3>();
        foreach (var skin in a.GetComponentsInChildren<SkinnedMeshRenderer>()) {
            if (!skin.sharedMesh || !skin.enabled) continue;
            var bones = skin.bones;
            var weights = skin.sharedMesh.boneWeights;
            var indices = Enumerable.Range(0, weights.Length).Where(i => {
                int k = weights[i].boneIndex0;
                return k < bones.Length && bones[k] == head;
            }).ToArray();
            if (indices.Length <= points.Length) continue;
            var mesh = new Mesh();
            try {
                skin.BakeMesh(mesh);
                var vertices = mesh.vertices;
                points = indices.Select(i => frame * (skin.transform.TransformPoint(vertices[i]) - chest.position)).ToArray();
            } finally { Object.DestroyImmediate(mesh); }
        }
        foreach (var v in points)
            file.WriteLine(FormattableString.Invariant($"{v.x:G8},{v.y:G8},{v.z:G8}"));
    }

    static void WriteSurface(StreamWriter file, GameObject copy, Transform hand, int side)
    {
        // Pick the densest hand mesh, avoiding most sleeves and accessories.
        var points = Array.Empty<Vector3>();
        foreach (var skin in copy.GetComponentsInChildren<SkinnedMeshRenderer>(true)) {
            if (!skin.sharedMesh) continue;
            var bones = skin.bones;
            var weights = skin.sharedMesh.boneWeights;
            var indices = Enumerable.Range(0, weights.Length).Where(i => {
                int k = weights[i].boneIndex0;
                return k < bones.Length && bones[k] && bones[k].IsChildOf(hand);
            }).ToArray();
            if (indices.Length <= points.Length) continue;
            var mesh = new Mesh();
            try {
                skin.BakeMesh(mesh);
                var v = mesh.vertices;
                points = indices.Select(i => Quaternion.Inverse(hand.rotation) *
                    (skin.transform.TransformPoint(v[i]) - hand.position)).ToArray();
            } finally {
                Object.DestroyImmediate(mesh);
            }
        }
        if (points.Length == 0) throw new InvalidOperationException("No hand skin for " + hand.name);
        foreach (var v in points)
            file.WriteLine(FormattableString.Invariant($"{side},{v.x:G8},{v.y:G8},{v.z:G8}"));
    }
}
