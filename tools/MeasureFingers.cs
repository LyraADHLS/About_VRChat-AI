// Place in Assets/Editor. Measure only a temporary humanoid, never the open scene.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

public static class MeasureFingers
{
    const int N = 17;
    static readonly string[] Sides = { "Left", "Right" };
    static readonly string[] Digits = { "Thumb", "Index", "Middle", "Ring", "Little" };

    [Serializable]
    class Calibration
    {
        public int version = 1;
        public string[] parameters;
        public int size = N;
        public float[] radii;
        public List<float> samples = new List<float>();
    }

    [MenuItem("Tools/VRC AI/Measure fingers")]
    static void Measure()
    {
        var source = Selection.activeGameObject;
        if (!source || !source.GetComponent<Animator>())
            throw new InvalidOperationException("Select a humanoid with an Animator.");
        var axes = EditorUtility.OpenFilePanel("Select finger-axes.txt", "", "txt");
        if (axes.Length == 0) return;
        var path = EditorUtility.OpenFilePanel("Finger controller", Application.dataPath, "controller");
        if (path.Length == 0) return;
        var controller = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>(FileUtil.GetProjectRelativePath(path));
        if (!controller) throw new InvalidOperationException("Choose a controller from this project.");
        Sample(source, controller, axes);
    }

    // A fingertip bone is near the last joint. Estimate the actual end and pad
    // from its skin once, then follow the bone without baking every single pose.
    class Tip
    {
        readonly Transform wrist, distal;
        readonly Vector3 end, pad;
        public readonly float radius;

        public Tip(Transform hand, Transform joint, Vector3[] points)
        {
            wrist = hand;
            distal = joint;
            if (points.Length < 12) throw new InvalidOperationException("Too few skin points on " + joint.name);
            var centre = points.Aggregate(Vector3.zero, (sum, p) => sum + p) / points.Length;
            Vector3 axis = centre.normalized;
            var cloud = points.Select(p => p - centre).ToArray();
            for (int k = 0; k < 8; k++)
                axis = cloud.Aggregate(Vector3.zero, (sum, p) => sum + p * Vector3.Dot(p, axis)).normalized;
            var cap = points.OrderByDescending(p => Vector3.Dot(p, axis)).Take(Math.Max(3, points.Length / 24)).ToArray();
            end = cap.Aggregate(Vector3.zero, (sum, p) => sum + p) / cap.Length;
            var widths = cloud.Select(p => Vector3.Cross(p, axis).magnitude).OrderBy(v => v).ToArray();
            radius = widths[widths.Length * 2 / 3];
            if (radius <= 0 || Vector3.Dot(end, axis) <= radius)
                throw new InvalidOperationException("Invalid fingertip surface on " + joint.name);
            pad = end - radius * axis;
        }

        public Vector3 Local(bool usePad)
        {
            return Quaternion.Inverse(wrist.rotation) *
                (distal.position - wrist.position + distal.rotation * (usePad ? pad : end));
        }
    }

    static Tip[] FindTips(Animator animator)
    {
        Transform Bone(string key) => animator.GetBoneTransform((HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), key))
            ?? throw new InvalidOperationException("Missing finger bone " + key);
        var hands = Sides.Select(s => Bone(s + "Hand")).ToArray();
        var bones = Sides.SelectMany(s => Digits.Select(d => Bone(s + d + "Distal"))).ToArray();
        var surfaces = bones.Select(b => Array.Empty<Vector3>()).ToArray();
        foreach (var skin in animator.GetComponentsInChildren<SkinnedMeshRenderer>()) {
            if (!skin.enabled || !skin.sharedMesh) continue;
            var indices = skin.bones.Select(b => Array.IndexOf(bones, b)).ToArray();
            if (indices.All(k => k < 0)) continue;
            var weights = skin.sharedMesh.boneWeights;
            var mesh = new Mesh();
            try {
                skin.BakeMesh(mesh);
                var vertices = mesh.vertices;
                var groups = Enumerable.Range(0, weights.Length)
                    .Where(i => weights[i].boneIndex0 < indices.Length).GroupBy(i => indices[weights[i].boneIndex0]);
                foreach (var group in groups) {
                    int k = group.Key;
                    if (k < 0 || group.Count() <= surfaces[k].Length) continue;
                    var bone = bones[k];
                    surfaces[k] = group.Select(i => Quaternion.Inverse(bone.rotation) *
                        (skin.transform.TransformPoint(vertices[i]) - bone.position)).ToArray();
                }
            } finally { Object.DestroyImmediate(mesh); }
        }
        return bones.Select((b, i) => new Tip(hands[i / 5], b, surfaces[i])).ToArray();
    }

    public static void Sample(GameObject source, RuntimeAnimatorController controller, string axesPath)
    {
        var keys = File.ReadAllLines(axesPath);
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
            bool grip = keys.Length == 4;
            if (!a.isHuman || (!grip && keys.Length != 14) || keys.Distinct().Count() != keys.Length ||
                keys.Any(k => !parameters.TryGetValue(k, out var t) || t != AnimatorControllerParameterType.Float))
                throw new InvalidOperationException("Expected 4 grip/index or 14 independent finger float parameters.");
            void Apply(float[] values)
            {
                for (int i = 0; i < keys.Length; i++) a.SetFloat(keys[i], values[i]);
                for (int i = 0; i < 20; i++) a.Update(1f / 60);
            }
            Apply(new float[keys.Length]);
            var tips = FindTips(a);
            var result = new Calibration { parameters = keys, radii = tips.Select(t => t.radius).ToArray() };
            // Sample each digit over its two inputs. For a coupled hand they
            // are the same grip/index pair for every digit.
            var grid = new Vector3[N, N, 10, 2];
            for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) {
                float Axis(int n) => n * 2f / (N - 1) - 1;
                Apply(keys.Select((_, i) => grip ? (i % 2 == 0 ? r : c) / (N - 1f)
                                                   : Axis(i % 7 < 5 ? r : c)).ToArray());
                for (int k = 0; k < 10; k++) for (int p = 0; p < 2; p++) {
                    var v = grid[r, c, k, p] = tips[k].Local(p == 1);
                    result.samples.AddRange(new[] { v.x, v.y, v.z });
                }
            }
            var random = new System.Random(904);
            float worst = 0;
            for (int test = 0; test < 100; test++) {
                var values = keys.Select(_ => (float)(grip ? random.NextDouble() : random.NextDouble() * 2 - 1)).ToArray();
                Apply(values);
                for (int k = 0; k < 10; k++) {
                    int start = (k / 5) * (keys.Length / 2);
                    float Coord(int j) => (grip ? values[start+j] : (values[start+j] + 1) / 2) * (N - 1);
                    float u = Coord(grip ? 0 : k % 5), v = Coord(grip ? 1 : k % 5 == 0 ? 5 : 6);
                    int r = Math.Min(N - 2, (int)u), c = Math.Min(N - 2, (int)v);
                    for (int p = 0; p < 2; p++) {
                        Vector3 Row(int i) => Vector3.Lerp(grid[i,c,k,p], grid[i,c+1,k,p], v - c);
                        var prediction = Vector3.Lerp(Row(r), Row(r + 1), u - r);
                        worst = Mathf.Max(worst, Vector3.Distance(prediction, tips[k].Local(p == 1)));
                    }
                }
            }
            float scale = result.radii.Average();
            for (int k = 0; k < 10; k++) {
                var curl = Vector3.Distance(grid[0,N/2,k,0], grid[N-1,N/2,k,0]);
                var fan = Vector3.Distance(grid[N/2,0,k,0], grid[N/2,N-1,k,0]);
                if (grip ? (k % 5 == 1 ? fan : curl) < scale : curl < scale || (k % 5 < 2 && fan < scale))
                    throw new InvalidOperationException("Check finger mapping on " + Sides[k/5] + " " + Digits[k%5]);
            }
            if (!(worst < .5f * scale))
                throw new InvalidOperationException($"Fingertip validation failed ({1000 * worst:F2} mm). Check axis coupling.");
            var output = Path.Combine(Path.GetDirectoryName(axesPath), "finger-calibration.json");
            File.WriteAllText(output, JsonUtility.ToJson(result));
            Debug.Log($"Validated ten fingertips, maximum error {1000 * worst:F2} mm. Saved {output}");
        } finally { Object.DestroyImmediate(copy); }
    }
}
