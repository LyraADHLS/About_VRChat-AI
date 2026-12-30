// Put this file under Assets/Editor. Only the newly created controller is edited.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public static class ArmHandoff
{
    [MenuItem("Tools/VRC AI/Copy controller with smooth handoffs")]
    static void CopySelected()
    {
        var source = Selection.activeObject as AnimatorController;
        if (!source) throw new InvalidOperationException("Select a .controller in the Project window.");
        var axes = EditorUtility.OpenFilePanel("Select arm-axes.txt or finger-axes.txt", "", "txt");
        if (axes.Length == 0) return;
        var result = CreateCopy(source, File.ReadAllLines(axes));
        Selection.activeObject = result;
        EditorGUIUtility.PingObject(result);
    }

    public static AnimatorController CreateCopy(AnimatorController source, string[] axes)
    {
        var original = AssetDatabase.GetAssetPath(source);
        if (!original.StartsWith("Assets/", StringComparison.Ordinal) || !original.EndsWith(".controller"))
            throw new InvalidOperationException("Select a saved controller in Assets.");
        var floats = source.parameters.Where(p => p.type == AnimatorControllerParameterType.Float)
            .Select(p => p.name).ToArray();
        if ((axes.Length != 12 && axes.Length != 4 && axes.Length != 14) ||
            axes.Distinct().Count() != axes.Length || axes.Except(floats).Any())
            throw new InvalidOperationException("The selected axes do not match this controller.");

        var path = AssetDatabase.GenerateUniqueAssetPath(Path.ChangeExtension(original, null) + " Smooth.controller");
        if (!AssetDatabase.CopyAsset(original, path)) throw new IOException("Cannot copy " + original);
        try {
            var copy = AssetDatabase.LoadAssetAtPath<AnimatorController>(path);
            var changed = new List<string>();
            foreach (var layer in copy.layers)
                if (Adjust(layer, path, axes)) changed.Add(layer.name);
            if (changed.Count == 0)
                throw new InvalidOperationException("No compatible handoffs require changes. No copy kept.");
            EditorUtility.SetDirty(copy);
            AssetDatabase.SaveAssetIfDirty(copy);
            Debug.Log("Created " + path + ". Adjusted layers: " + string.Join(", ", changed), copy);
            return copy;
        }
        catch {
            AssetDatabase.DeleteAsset(path);
            throw;
        }
    }

    static bool Adjust(AnimatorControllerLayer layer, string path, string[] axes)
    {
        var machine = layer.stateMachine;
        if (!machine || layer.syncedLayerIndex >= 0 || machine.anyStateTransitions.Length != 0 ||
            machine.stateMachines.Length != 0) return false;
        var rest = machine.defaultState;
        var active = machine.states.FirstOrDefault(s => s.state.name == "Controlled").state;
        if (!rest || rest.name != "Released" || AssetDatabase.GetAssetPath(rest) != path ||
            !active || !(active.motion is BlendTree tree) || !(rest.motion is AnimationClip)) return false;
        if (machine.states.Any(s => s.state != rest && s.state != active &&
            (s.state.name != "Settling" || s.state.motion != tree))) return false;
        var links = machine.states.SelectMany(s => s.state.transitions).ToArray();
        if (links.Length == 0 || links.Any(t => t.conditions.Length == 0 ||
            t.conditions.Any(c => !axes.Contains(c.parameter)))) return false;

        // Tracking still changes owners on the original schedule. Keep sampling
        // the live pose through that handoff only if zero is the exact rest clip.
        Motion zero = tree;
        var seen = new HashSet<BlendTree>();
        while (zero is BlendTree branch) {
            if (!seen.Add(branch) || branch.blendType != BlendTreeType.Simple1D ||
                !axes.Contains(branch.blendParameter)) return false;
            var centre = branch.children.Where(c => c.threshold == 0).ToArray();
            if (centre.Length != 1 || centre[0].mirror) return false;
            zero = centre[0].motion;
        }
        if (zero != rest.motion) return false;
        rest.motion = tree;
        EditorUtility.SetDirty(rest);
        return true;
    }
}
