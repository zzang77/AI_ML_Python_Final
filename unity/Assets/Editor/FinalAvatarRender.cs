using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// Final project: draws the BlazePose motions of CSV files on a humanoid avatar.
///
/// 1) Headless batch render (one JPG per CSV frame):
///    Unity.exe -batchmode -projectPath PROJECT -executeMethod FinalAvatarRender.Run
///              -csvDir DIR -outDir DIR [-size 600] [-camYaw 0] [-camPitch 10]
///              [-camDist 5.4] [-lookAtY 1.0] [-ground 1] [-arrow 1] [-smooth 1] [-quality 90] [-ssaa 4]
///              -logFile FILE -quit
///    (do not pass -nographics: rendering needs the GPU)
///    Output: OUTDIR/csvName/00000.jpg, 00001.jpg, ...
///
/// 2) Menu "Final Project":
///    - Open Demo Scene            -> opens Assets/Scenes/FinalDemo.unity (press Play)
///    - Batch Render CSV Folder... -> same render as 1) with folder pickers
///    - Rebuild Demo Scene         -> recreates FinalDemo.unity
/// </summary>
public static class FinalAvatarRender
{
    public const string DemoScenePath = "Assets/Scenes/FinalDemo.unity";
    public const string DefaultAvatarPath = "Assets/Ch03_nonPBR@T-Pose.fbx";

    public class Options
    {
        public int size = 600;
        public float camYaw = 0f;
        public float camPitch = 10f;
        public float camDist = FinalStage.CameraDistance;   // smaller = avatar larger in the picture
        public float lookAtY = FinalStage.LookAtHeight;
        public bool ground = true;
        public bool arrow = true;
        public bool smooth = true;
        public int quality = 90;
        public int ssaa = 4;   // anti-aliasing by supersampling: 1 (off), 2 or 4 times the output size
        public string avatarPath = DefaultAvatarPath;
    }

    // ------------------------------------------------------------ command line

    public static void Run()
    {
        int exitCode = 0;
        try
        {
            string[] args = Environment.GetCommandLineArgs();
            string csvDir = GetArg(args, "-csvDir", null);
            string outDir = GetArg(args, "-outDir", null);
            if (string.IsNullOrEmpty(csvDir) || string.IsNullOrEmpty(outDir))
                throw new ArgumentException("Usage: -executeMethod FinalAvatarRender.Run -csvDir <dir> -outDir <dir> [-size 600] [-camYaw 0] [-camPitch 10]");

            CultureInfo inv = CultureInfo.InvariantCulture;
            var opt = new Options();
            opt.size = int.Parse(GetArg(args, "-size", "600"), inv);
            opt.camYaw = float.Parse(GetArg(args, "-camYaw", "0"), inv);
            opt.camPitch = float.Parse(GetArg(args, "-camPitch", "10"), inv);
            opt.camDist = float.Parse(GetArg(args, "-camDist", opt.camDist.ToString(inv)), inv);
            opt.lookAtY = float.Parse(GetArg(args, "-lookAtY", opt.lookAtY.ToString(inv)), inv);
            opt.ground = GetArg(args, "-ground", "1") != "0";
            opt.arrow = GetArg(args, "-arrow", "1") != "0";
            opt.smooth = GetArg(args, "-smooth", "1") != "0";
            opt.quality = int.Parse(GetArg(args, "-quality", "90"), inv);
            opt.ssaa = int.Parse(GetArg(args, "-ssaa", "4"), inv);
            opt.avatarPath = GetArg(args, "-avatar", DefaultAvatarPath);

            RenderFolder(csvDir, outDir, opt, false);
        }
        catch (Exception e)
        {
            Debug.LogError("[FinalAvatarRender] FAILED: " + e);
            exitCode = 1;
        }
        if (Application.isBatchMode) EditorApplication.Exit(exitCode);
    }

    static string GetArg(string[] args, string name, string fallback)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
        return fallback;
    }

    // ------------------------------------------------------------ rendering

    /// <summary>Renders every motion CSV of csvDir. Returns the number of images written.</summary>
    public static int RenderFolder(string csvDir, string outDir, Options opt, bool showProgress)
    {
        var watch = System.Diagnostics.Stopwatch.StartNew();
        List<string> files = FinalMotionClip.FindMotionFiles(csvDir);
        if (files.Count == 0) throw new Exception("No motion CSV (*.csv, not *_pred.csv) in " + csvDir);
        Directory.CreateDirectory(outDir);

        GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(opt.avatarPath);
        if (prefab == null) throw new Exception("Avatar asset not found: " + opt.avatarPath);

        // A fresh, unsaved scene: nothing of the project's own scenes is touched.
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        FinalStage.Rig rig = FinalStage.Build(opt.arrow);
        FinalAvatar avatar = FinalAvatar.Spawn(prefab, rig.root.transform);

        var camGo = new GameObject("FinalRenderCamera");
        var cam = camGo.AddComponent<Camera>();
        cam.enabled = false;                 // rendered by hand, once per frame
        cam.aspect = 1f;
        FinalStage.PlaceCamera(cam, rig, opt.camYaw, opt.camPitch, opt.camDist, opt.lookAtY);

        // Anti-aliasing: the camera draws 4x (or 2x) larger without MSAA and the picture is
        // then halved with exact 2x2 averages. Hardware MSAA is not used on purpose: on this
        // GPU it gave slightly different pixels each time the very same pose was rendered,
        // which would break "same input -> same image".
        int ss = opt.ssaa >= 4 ? 4 : (opt.ssaa >= 2 ? 2 : 1);
        while (ss > 1 && opt.size * ss > SystemInfo.maxTextureSize) ss /= 2;
        RenderTexture rtBig = NewTarget(opt.size * ss, 24);
        RenderTexture rtHalf = ss == 4 ? NewTarget(opt.size * 2, 0) : null;
        RenderTexture rt = ss > 1 ? NewTarget(opt.size, 0) : rtBig;
        var tex = new Texture2D(opt.size, opt.size, TextureFormat.RGB24, false);
        cam.targetTexture = rtBig;

        Debug.Log(string.Format(CultureInfo.InvariantCulture,
            "[FinalAvatarRender] {0} clip(s), avatar={1}, size={2}, camYaw={3}, camPitch={4}, fov={5}, dist={6}, lookAtY={7}, ground={8}, arrow={9}, smooth={10}, avatarRestLeg={11:0.000}m, ssaa={12}",
            files.Count, opt.avatarPath, opt.size, opt.camYaw, opt.camPitch, FinalStage.CameraFov,
            opt.camDist, opt.lookAtY, opt.ground, opt.arrow, opt.smooth, avatar.RestLegLength, ss));

        int written = 0;
        var frameName = new Regex(@"^\d{5}\.jpg$");
        try
        {
            for (int c = 0; c < files.Count; c++)
            {
                FinalMotionClip clip = FinalMotionClip.Load(files[c], opt.smooth);
                float scale = avatar.FitToClip(clip);

                string clipDir = Path.Combine(outDir, clip.name);
                Directory.CreateDirectory(clipDir);
                // remove frames of an earlier (maybe longer) render of the same clip
                foreach (string old in Directory.GetFiles(clipDir, "*.jpg"))
                    if (frameName.IsMatch(Path.GetFileName(old))) File.Delete(old);

                Vector2 vmin = new Vector2(float.MaxValue, float.MaxValue), vmax = new Vector2(float.MinValue, float.MinValue);
                float errSum = 0f, errMax = 0f, soleMin = float.MaxValue, soleMax = float.MinValue;
                for (int f = 0; f < clip.FrameCount; f++)
                {
                    if (showProgress && (f % 10 == 0) && EditorUtility.DisplayCancelableProgressBar(
                            "Final Project - avatar render", clip.name + "  " + f + " / " + clip.FrameCount,
                            (c + f / (float)clip.FrameCount) / files.Count))
                        throw new OperationCanceledException("Cancelled by user.");

                    avatar.Pose(clip.frames[f], opt.ground);
                    FinalStage.UpdateArrow(rig, avatar);
                    avatar.ViewportBounds(cam, ref vmin, ref vmax);
                    float err = avatar.LimbDirectionError(clip.frames[f]);
                    errSum += err;
                    errMax = Mathf.Max(errMax, err);
                    float sole = avatar.LowestSoleHeight();
                    soleMin = Mathf.Min(soleMin, sole);
                    soleMax = Mathf.Max(soleMax, sole);

                    cam.Render();
                    if (ss == 4) { Graphics.Blit(rtBig, rtHalf); Graphics.Blit(rtHalf, rt); }
                    else if (ss == 2) Graphics.Blit(rtBig, rt);
                    RenderTexture.active = rt;
                    tex.ReadPixels(new Rect(0, 0, opt.size, opt.size), 0, 0, false);
                    RenderTexture.active = null;
                    File.WriteAllBytes(Path.Combine(clipDir, f.ToString("D5") + ".jpg"), tex.EncodeToJPG(opt.quality));
                    written++;
                }

                bool inside = vmin.x > 0.04f && vmin.y > 0.04f && vmax.x < 0.96f && vmax.y < 0.96f;
                string msg = string.Format(CultureInfo.InvariantCulture,
                    "[FinalAvatarRender] {0}: {1} frames -> {2} | avatarScale={3:0.000} (clip leg {4:0.000} m) | bones in view x[{5:0.00}..{6:0.00}] y[{7:0.00}..{8:0.00}] {9}" +
                    " | limb direction error mean {10:0.00} deg, max {11:0.00} deg | lowest sole above floor {12:0.000}..{13:0.000} m",
                    clip.name, clip.FrameCount, clipDir, scale, clip.MedianLegLength(),
                    vmin.x, vmax.x, vmin.y, vmax.y, inside ? "OK" : "WARNING: body touches the image border",
                    errSum / Mathf.Max(1, clip.FrameCount), errMax, soleMin, soleMax);
                if (inside) Debug.Log(msg); else Debug.LogWarning(msg);
            }
        }
        finally
        {
            if (showProgress) EditorUtility.ClearProgressBar();
            cam.targetTexture = null;
            RenderTexture.active = null;
            foreach (RenderTexture r in new[] { rtBig, rtHalf, rt })
            {
                if (r == null) continue;
                r.Release();
                UnityEngine.Object.DestroyImmediate(r);
            }
            UnityEngine.Object.DestroyImmediate(tex);
        }

        Debug.Log(string.Format(CultureInfo.InvariantCulture,
            "[FinalAvatarRender] DONE: {0} images in {1:0.0} s -> {2}", written, watch.Elapsed.TotalSeconds, outDir));
        return written;
    }

    static RenderTexture NewTarget(int size, int depthBits)
    {
        var r = new RenderTexture(size, size, depthBits, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        r.antiAliasing = 1;
        r.filterMode = FilterMode.Bilinear;
        r.wrapMode = TextureWrapMode.Clamp;
        r.useMipMap = false;
        r.Create();
        return r;
    }

    // ------------------------------------------------------------ demo scene

    /// <summary>Creates Assets/Scenes/FinalDemo.unity (camera + FinalDemoPlayer). Also usable with -executeMethod.</summary>
    public static void BuildDemoScene()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(DemoScenePath));
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var camGo = new GameObject("Main Camera");
        camGo.tag = "MainCamera";
        var cam = camGo.AddComponent<Camera>();
        camGo.AddComponent<AudioListener>();
        FinalStage.PlaceCamera(cam, null, 0f, 10f);

        var playerGo = new GameObject("FinalDemo (press Play)");
        var player = playerGo.AddComponent<FinalDemoPlayer>();
        player.avatarPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(DefaultAvatarPath);
        player.targetCamera = cam;

        if (!EditorSceneManager.SaveScene(scene, DemoScenePath))
            throw new Exception("Could not save " + DemoScenePath);
        Debug.Log("[FinalAvatarRender] demo scene saved: " + DemoScenePath);
    }

    // ------------------------------------------------------------ menu

    [MenuItem("Final Project/Open Demo Scene", false, 1)]
    static void MenuOpenDemoScene()
    {
        if (EditorApplication.isPlaying)
        {
            EditorUtility.DisplayDialog("Final Project", "Stop Play mode first.", "OK");
            return;
        }
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        if (!File.Exists(DemoScenePath)) BuildDemoScene();
        else EditorSceneManager.OpenScene(DemoScenePath, OpenSceneMode.Single);
        EditorUtility.DisplayDialog("Final Project",
            "FinalDemo scene is open.\n\nPress the Play button (top centre) to watch every CSV in\nAssets/StreamingAssets/FinalDemo/ on the avatar.\n\n" +
            "Space = pause, Up/Down = previous/next clip, Left/Right = orbit camera.", "OK");
    }

    [MenuItem("Final Project/Batch Render CSV Folder...", false, 2)]
    static void MenuBatchRender()
    {
        if (EditorApplication.isPlaying)
        {
            EditorUtility.DisplayDialog("Final Project", "Stop Play mode first.", "OK");
            return;
        }
        string csvDir = EditorUtility.OpenFolderPanel("1/2  Folder with the motion CSV files", Application.streamingAssetsPath, "");
        if (string.IsNullOrEmpty(csvDir)) return;
        string outDir = EditorUtility.OpenFolderPanel("2/2  Output folder for the JPG frames", Path.GetDirectoryName(csvDir), "");
        if (string.IsNullOrEmpty(outDir)) return;

        // The render uses a temporary empty scene, so the open scene is saved first and reopened afterwards.
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        string previousScene = EditorSceneManager.GetActiveScene().path;
        try
        {
            int n = RenderFolder(csvDir, outDir, new Options(), true);
            EditorUtility.DisplayDialog("Final Project", n + " images written to\n" + outDir, "OK");
            EditorUtility.RevealInFinder(outDir);
        }
        catch (Exception e)
        {
            Debug.LogException(e);
            EditorUtility.DisplayDialog("Final Project", "Render failed:\n" + e.Message, "OK");
        }
        finally
        {
            if (!string.IsNullOrEmpty(previousScene) && File.Exists(previousScene))
                EditorSceneManager.OpenScene(previousScene, OpenSceneMode.Single);
            else
                EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        }
    }

    [MenuItem("Final Project/Rebuild Demo Scene", false, 20)]
    static void MenuRebuildDemoScene()
    {
        if (EditorApplication.isPlaying) return;
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        if (File.Exists(DemoScenePath) && !EditorUtility.DisplayDialog("Final Project",
                "Overwrite " + DemoScenePath + " ?", "Overwrite", "Cancel")) return;
        BuildDemoScene();
    }
}
