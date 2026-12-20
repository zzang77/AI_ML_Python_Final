using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

/// <summary>
/// Play-mode viewer for the final project. Open Assets/Scenes/FinalDemo.unity and
/// press Play: every motion CSV found in the folder is played on the humanoid
/// avatar in a loop at 30 fps. If "name_pred.csv" sits next to "name.csv", the
/// predicted label, the class probabilities and correct / wrong are shown.
///
/// Keys:  Space = pause,  Up / Down = previous / next clip,
///        Left / Right = orbit the camera,  Home = back to the video's viewpoint.
/// </summary>
public class FinalDemoPlayer : MonoBehaviour
{
    [Tooltip("Folder with the CSV files. A relative path is looked up inside Assets/StreamingAssets.")]
    public string csvFolder = "FinalDemo";
    [Tooltip("Humanoid character model. Empty = Assets/Ch03_nonPBR@T-Pose.fbx")]
    public GameObject avatarPrefab;
    public Camera targetCamera;
    public float fps = 30f;
    [Tooltip("0 = the original video's viewpoint, 180 = from behind")]
    public float camYaw = 0f;
    public float camPitch = 10f;
    [Tooltip("Metres between camera and avatar. Smaller = avatar larger.")]
    public float camDistance = FinalStage.CameraDistance;
    public bool groundFeet = true;
    public bool showFacingArrow = true;
    public bool smooth = true;

    const string DefaultAvatarAssetPath = "Assets/Ch03_nonPBR@T-Pose.fbx";

    class Item
    {
        public FinalMotionClip clip;
        public FinalPredTrack pred;
    }

    readonly List<Item> items = new List<Item>();
    FinalStage.Rig rig;
    FinalAvatar avatar;
    int clipIndex;
    int frameIndex;
    float clipTime;
    bool paused;
    string error;

    // GUI
    Font guiFont;
    bool korean;
    GUIStyle sTitle, sText, sBig, sSmall;
    Texture2D white;

    static readonly Color[] ClassColors =
    {
        new Color32(96, 165, 250, 255), new Color32(52, 211, 153, 255), new Color32(251, 146, 60, 255),
        new Color32(192, 132, 252, 255), new Color32(248, 113, 113, 255),
    };

    void Start()
    {
        try
        {
            Application.targetFrameRate = 60;

            string folder = ResolveFolder();
            foreach (string path in FinalMotionClip.FindMotionFiles(folder))
            {
                var item = new Item();
                item.clip = FinalMotionClip.Load(path, smooth);
                string predPath = FinalMotionClip.PredPathFor(path);
                if (File.Exists(predPath)) item.pred = FinalPredTrack.Load(predPath);
                items.Add(item);
                Debug.Log("[FinalDemo] loaded " + item.clip.name + " (" + item.clip.FrameCount + " frames" +
                          (item.pred != null ? ", with predictions" : "") + ")");
            }
            if (items.Count == 0)
            {
                error = "No motion CSV found in:\n" + folder;
                Debug.LogError("[FinalDemo] " + error);
            }

            rig = FinalStage.Build(showFacingArrow);

            GameObject prefab = avatarPrefab;
#if UNITY_EDITOR
            if (prefab == null) prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>(DefaultAvatarAssetPath);
#endif
            avatar = FinalAvatar.Spawn(prefab, rig.root.transform);

            if (targetCamera == null) targetCamera = Camera.main;
            if (targetCamera == null)
            {
                var camGo = new GameObject("Main Camera");
                camGo.tag = "MainCamera";
                targetCamera = camGo.AddComponent<Camera>();
            }
            FinalStage.PlaceCamera(targetCamera, rig, camYaw, camPitch, camDistance);

            if (items.Count > 0) SelectClip(0);
        }
        catch (Exception e)
        {
            error = e.Message;
            Debug.LogException(e);
        }
    }

    string ResolveFolder()
    {
        if (string.IsNullOrEmpty(csvFolder)) return Application.streamingAssetsPath;
        if (Path.IsPathRooted(csvFolder)) return csvFolder;
        return Path.Combine(Application.streamingAssetsPath, csvFolder);
    }

    void SelectClip(int index)
    {
        clipIndex = (index % items.Count + items.Count) % items.Count;
        clipTime = 0f;
        frameIndex = 0;
        avatar.FitToClip(items[clipIndex].clip);
    }

    void Update()
    {
        if (avatar == null || items.Count == 0) return;

        if (Input.GetKeyDown(KeyCode.Space)) paused = !paused;
        if (Input.GetKeyDown(KeyCode.DownArrow)) SelectClip(clipIndex + 1);
        if (Input.GetKeyDown(KeyCode.UpArrow)) SelectClip(clipIndex - 1);
        if (Input.GetKey(KeyCode.LeftArrow)) camYaw += 90f * Time.deltaTime;
        if (Input.GetKey(KeyCode.RightArrow)) camYaw -= 90f * Time.deltaTime;
        if (Input.GetKeyDown(KeyCode.Home)) camYaw = 0f;
        FinalStage.PlaceCamera(targetCamera, rig, camYaw, camPitch, camDistance);

        if (!paused)
        {
            clipTime += Time.deltaTime;
            int f = Mathf.FloorToInt(clipTime * fps);
            if (f >= items[clipIndex].clip.FrameCount) SelectClip(clipIndex + 1);   // loop through all clips
            else frameIndex = f;
        }
    }

    void LateUpdate()
    {
        if (avatar == null || items.Count == 0) return;
        FinalMotionClip clip = items[clipIndex].clip;
        frameIndex = Mathf.Clamp(frameIndex, 0, clip.FrameCount - 1);
        avatar.Pose(clip.frames[frameIndex], groundFeet);
        FinalStage.UpdateArrow(rig, avatar);
    }

    // ------------------------------------------------------------------ GUI

    void InitGui()
    {
        if (sText != null) return;

        // Hangul needs a font that has the glyphs; use an installed Korean OS font,
        // otherwise fall back to English labels.
        var installed = new HashSet<string>(Font.GetOSInstalledFontNames());
        foreach (string name in new[] { "Malgun Gothic", "맑은 고딕", "NanumGothic", "Noto Sans CJK KR", "Gulim", "Apple SD Gothic Neo" })
        {
            if (!installed.Contains(name)) continue;
            guiFont = Font.CreateDynamicFontFromOSFont(name, 20);
            break;
        }
        korean = guiFont != null;

        white = new Texture2D(1, 1);
        white.SetPixel(0, 0, Color.white);
        white.Apply();

        sText = new GUIStyle(GUI.skin.label) { fontSize = 18, richText = true, wordWrap = false };
        sText.clipping = TextClipping.Overflow;   // Hangul glyphs are taller than the default label box
        sText.alignment = TextAnchor.UpperLeft;
        sText.padding = new RectOffset(0, 0, 0, 0);
        sText.normal.textColor = new Color32(226, 232, 240, 255);
        if (guiFont != null) sText.font = guiFont;
        sTitle = new GUIStyle(sText) { fontSize = 20, fontStyle = FontStyle.Bold };
        sBig = new GUIStyle(sText) { fontSize = 30, fontStyle = FontStyle.Bold };
        sSmall = new GUIStyle(sText) { fontSize = 15 };
        sSmall.normal.textColor = new Color32(148, 163, 184, 255);
    }

    string T(string ko, string en) { return korean ? ko : en; }

    string ClassLabel(string cls)
    {
        if (!korean) return cls;
        switch (cls)
        {
            case "deadlift": return "데드리프트 (deadlift)";
            case "lunge": return "런지 (lunge)";
            case "squat_clean": return "스쿼트 클린 (squat_clean)";
            default: return cls;
        }
    }

    void Fill(Rect r, Color c)
    {
        Color old = GUI.color;
        GUI.color = c;
        GUI.DrawTexture(r, white);
        GUI.color = old;
    }

    void OnGUI()
    {
        InitGui();
        float scale = Mathf.Max(0.6f, Screen.height / 720f);
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
        float screenW = Screen.width / scale, screenH = Screen.height / scale;

        if (!string.IsNullOrEmpty(error))
        {
            Fill(new Rect(16, 16, 640, 90), new Color(0.3f, 0.05f, 0.05f, 0.9f));
            GUI.Label(new Rect(28, 24, 620, 80), "FinalDemo: " + error, sText);
            return;
        }
        if (items.Count == 0 || avatar == null) return;

        Item item = items[clipIndex];
        FinalPredTrack.Row row = item.pred != null ? item.pred.Get(frameIndex) : null;
        int nClass = item.pred != null ? item.pred.classNames.Length : 0;

        const float x = 16f, w = 400f, pad = 14f;
        float h = pad + 32 + 30 + (row != null ? 10 + 26 + 46 + nClass * 30 + 12 + 40 : 34) + pad;
        Fill(new Rect(x, 16, w, h), new Color(0.06f, 0.09f, 0.16f, 0.86f));

        float y = 16 + pad;
        GUI.Label(new Rect(x + pad, y, w - 2 * pad, 28),
            string.Format("{0}  ({1}/{2})", item.clip.name, clipIndex + 1, items.Count), sTitle);
        y += 32;
        GUI.Label(new Rect(x + pad, y, w - 2 * pad, 24),
            string.Format(T("프레임 {0} / {1}   ({2:0.0}초)", "frame {0} / {1}   ({2:0.0} s)"),
                frameIndex, item.clip.FrameCount - 1, frameIndex / fps) + (paused ? T("   [일시정지]", "   [paused]") : ""),
            sText);
        y += 30;

        if (row == null)
        {
            GUI.Label(new Rect(x + pad, y + 6, w - 2 * pad, 24),
                T("예측 파일 없음: ", "no prediction file: ") + item.clip.name + "_pred.csv", sSmall);
        }
        else
        {
            y += 10;
            GUI.Label(new Rect(x + pad, y, w - 2 * pad, 24), T("모델 예측", "model prediction"), sSmall);
            y += 26;
            int predIdx = Array.IndexOf(item.pred.classNames, row.pred);
            Color predCol = predIdx >= 0 ? ClassColors[predIdx % ClassColors.Length] : Color.white;
            Color oldText = sBig.normal.textColor;
            sBig.normal.textColor = predCol;
            GUI.Label(new Rect(x + pad, y, w - 2 * pad, 40), ClassLabel(row.pred), sBig);
            sBig.normal.textColor = oldText;
            y += 46;

            for (int c = 0; c < nClass; c++)
            {
                Color col = ClassColors[c % ClassColors.Length];
                GUI.Label(new Rect(x + pad, y, 130, 24), item.pred.classNames[c], sSmall);
                Rect bar = new Rect(x + pad + 132, y + 5, 170, 16);
                Fill(bar, new Color(1f, 1f, 1f, 0.10f));
                Fill(new Rect(bar.x, bar.y, bar.width * Mathf.Clamp01(row.probs[c]), bar.height), col);
                GUI.Label(new Rect(bar.xMax + 8, y, 70, 24), (row.probs[c] * 100f).ToString("0.0") + "%", sSmall);
                y += 30;
            }

            y += 12;
            if (!string.IsNullOrEmpty(row.truth))
            {
                bool ok = row.pred == row.truth;
                Color c = ok ? (Color)new Color32(34, 197, 94, 255) : (Color)new Color32(239, 68, 68, 255);
                Fill(new Rect(x + pad, y, w - 2 * pad, 36), new Color(c.r, c.g, c.b, 0.22f));
                Fill(new Rect(x + pad, y, 5, 36), c);
                string verdict = ok ? T("정답 (O)", "CORRECT") : T("오답 (X)", "WRONG");
                GUI.Label(new Rect(x + pad + 14, y + 6, w - 2 * pad - 14, 28),
                    verdict + "   " + T("실제 동작: ", "truth: ") + row.truth, sText);
            }
        }

        string help = T(
            "Space 일시정지 · ↑/↓ 이전/다음 클립 · ←/→ 카메라 회전 · Home 원래 시점   |   노란 화살표 = 몸 앞쪽",
            "Space pause · Up/Down prev/next clip · Left/Right orbit camera · Home reset view   |   yellow arrow = front of the body");
        Fill(new Rect(0, screenH - 34, screenW, 34), new Color(0.06f, 0.09f, 0.16f, 0.8f));
        GUI.Label(new Rect(16, screenH - 30, screenW - 32, 26),
            help + string.Format("   |   yaw {0:0}°", Mathf.Repeat(camYaw + 180f, 360f) - 180f), sSmall);
    }
}
