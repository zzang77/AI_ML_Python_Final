using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// The "studio" every clip is shown in: dark background, grid floor, three lights
/// and one fixed camera framing. Shared by the batch renderer (Assets/Editor/
/// FinalAvatarRender.cs) and the Play-mode demo (FinalDemoPlayer.cs) so both look
/// the same.
///
/// World units are the CSV's metres. Unity position = (-x, y, -z) of the CSV
/// (BlazeDataExtraction.ConvertBlazeToUnity), so the original video camera is on
/// the +Z side of the avatar looking towards -Z. camYaw = 0 puts our camera there.
/// </summary>
public static class FinalStage
{
    public static readonly Color32 BackgroundColor = new Color32(17, 24, 39, 255);

    // One framing for every clip, chosen so that a person with arms overhead
    // (about 2.1 m) and a wide lunge stance stay inside a square image.
    public const float CameraFov = 28f;        // vertical field of view, degrees
    public const float CameraDistance = 5.4f;  // default distance from the look-at point, metres
    public const float LookAtHeight = 1.0f;    // default height of the look-at point above the floor, metres

    public const float GridCell = 0.5f;        // floor grid spacing in metres

    public class Rig
    {
        public GameObject root;
        public Transform lightRig;   // rotated with the camera yaw so the visible side is always lit
        public GameObject floor;
        public Transform arrow;      // floor arrow that points where the chest faces
    }

    public static void DestroySafe(UnityEngine.Object o)
    {
        if (o == null) return;
        if (Application.isPlaying) UnityEngine.Object.Destroy(o);
        else UnityEngine.Object.DestroyImmediate(o);
    }

    /// <summary>Creates floor + lights + facing arrow and sets ambient light / fog of the active scene.</summary>
    public static Rig Build(bool withArrow = true)
    {
        var rig = new Rig();
        rig.root = new GameObject("FinalStage");

        // ---- environment (belongs to the active scene, nothing is saved to disk)
        RenderSettings.skybox = null;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.42f, 0.44f, 0.50f);
        RenderSettings.reflectionIntensity = 0f;
        RenderSettings.fog = true;                       // fades the far floor into the background
        RenderSettings.fogMode = FogMode.Linear;
        RenderSettings.fogColor = BackgroundColor;
        SetFog(CameraDistance);

        // ---- floor
        rig.floor = GameObject.CreatePrimitive(PrimitiveType.Plane); // 10 x 10 units
        rig.floor.name = "Floor";
        rig.floor.transform.SetParent(rig.root.transform, false);
        const float planeScale = 6f;                                  // 60 m x 60 m
        rig.floor.transform.localScale = new Vector3(planeScale, 1f, planeScale);
        DestroySafe(rig.floor.GetComponent<Collider>());
        var floorMat = new Material(Shader.Find("Standard"));
        floorMat.name = "FinalFloor";
        Texture2D grid = MakeGridTexture();
        floorMat.mainTexture = grid;
        float tiles = 10f * planeScale / GridCell;
        floorMat.mainTextureScale = new Vector2(tiles, tiles);
        floorMat.color = Color.white;
        floorMat.SetFloat("_Glossiness", 0f);
        floorMat.SetFloat("_Metallic", 0f);
        floorMat.SetFloat("_SpecularHighlights", 0f);
        floorMat.EnableKeyword("_SPECULARHIGHLIGHTS_OFF");
        floorMat.SetFloat("_GlossyReflections", 0f);
        floorMat.EnableKeyword("_GLOSSYREFLECTIONS_OFF");
        var floorRenderer = rig.floor.GetComponent<MeshRenderer>();
        floorRenderer.sharedMaterial = floorMat;
        floorRenderer.shadowCastingMode = ShadowCastingMode.Off;
        floorRenderer.receiveShadows = true;

        // ---- lights. In light-rig space the camera is on +Z (yaw 0).
        var lightRigGo = new GameObject("LightRig");
        lightRigGo.transform.SetParent(rig.root.transform, false);
        rig.lightRig = lightRigGo.transform;

        // key: above, on the camera's left, casts the floor shadow
        Light key = AddLight(rig.lightRig, "KeyLight", new Vector3(0.9f, 1.5f, 1.3f), 1.2f, new Color(1f, 0.98f, 0.95f));
        key.shadows = LightShadows.Soft;
        key.shadowStrength = 0.8f;
        key.shadowBias = 0.03f;
        key.shadowNormalBias = 0.3f;
        key.shadowResolution = LightShadowResolution.VeryHigh;
        // fill: low, on the camera's right
        AddLight(rig.lightRig, "FillLight", new Vector3(-1.3f, 0.5f, 0.9f), 0.6f, new Color(0.80f, 0.88f, 1f));
        // rim: from behind, separates the silhouette from the dark background
        AddLight(rig.lightRig, "RimLight", new Vector3(-0.5f, 1.0f, -1.3f), 0.55f, new Color(0.85f, 0.92f, 1f));

        // ---- facing arrow
        if (withArrow)
        {
            var arrowGo = new GameObject("FacingArrow");
            arrowGo.transform.SetParent(rig.root.transform, false);
            arrowGo.AddComponent<MeshFilter>().sharedMesh = MakeArrowMesh();
            var mr = arrowGo.AddComponent<MeshRenderer>();
            var arrowMat = new Material(Shader.Find("Unlit/Color"));
            arrowMat.name = "FinalArrow";
            arrowMat.color = new Color32(251, 191, 36, 255);
            mr.sharedMaterial = arrowMat;
            mr.shadowCastingMode = ShadowCastingMode.Off;
            mr.receiveShadows = false;
            rig.arrow = arrowGo.transform;
        }
        return rig;
    }

    static Light AddLight(Transform parent, string name, Vector3 fromDirection, float intensity, Color color)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.transform.localRotation = Quaternion.LookRotation(-fromDirection.normalized, Vector3.up);
        var l = go.AddComponent<Light>();
        l.type = LightType.Directional;
        l.intensity = intensity;
        l.color = color;
        l.shadows = LightShadows.None;
        return l;
    }

    /// <summary>One grid cell: dark slate with a thin lighter border line.</summary>
    static Texture2D MakeGridTexture()
    {
        const int n = 128;
        const int line = 2;
        var tex = new Texture2D(n, n, TextureFormat.RGBA32, true, false);
        tex.name = "FinalGrid";
        Color32 baseCol = new Color32(27, 36, 54, 255);
        Color32 lineCol = new Color32(60, 74, 102, 255);
        var px = new Color32[n * n];
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
            {
                bool onLine = x < line || y < line || x >= n - line || y >= n - line;
                px[y * n + x] = onLine ? lineCol : baseCol;
            }
        tex.SetPixels32(px);
        tex.wrapMode = TextureWrapMode.Repeat;
        tex.filterMode = FilterMode.Trilinear;
        tex.anisoLevel = 16;
        tex.Apply(true, false);
        return tex;
    }

    /// <summary>Flat arrow in the XZ plane pointing to +Z, origin at its tail.</summary>
    static Mesh MakeArrowMesh()
    {
        const float stemHalf = 0.035f, stemLen = 0.26f, headHalf = 0.11f, headLen = 0.20f;
        var v = new[]
        {
            new Vector3(-stemHalf, 0f, 0f), new Vector3(stemHalf, 0f, 0f),
            new Vector3(stemHalf, 0f, stemLen), new Vector3(-stemHalf, 0f, stemLen),
            new Vector3(-headHalf, 0f, stemLen), new Vector3(headHalf, 0f, stemLen),
            new Vector3(0f, 0f, stemLen + headLen),
        };
        // both windings so the arrow is visible from above regardless of culling
        var t = new[] { 0, 3, 2, 0, 2, 1, 4, 6, 5, 0, 2, 3, 0, 1, 2, 4, 5, 6 };
        var m = new Mesh();
        m.name = "FinalArrow";
        m.vertices = v;
        m.triangles = t;
        m.RecalculateBounds();
        return m;
    }

    /// <summary>
    /// Fixed camera on a circle around the vertical axis through the avatar.
    /// yaw 0   = the original video's viewpoint (camera on +Z looking to -Z)
    /// yaw 90  = seen from the original picture's left side, -90 = from its right side,
    /// yaw 180 = seen from behind. pitch = degrees the camera is raised above eye level.
    /// </summary>
    public static void PlaceCamera(Camera cam, Rig rig, float yawDeg, float pitchDeg,
        float distance = CameraDistance, float lookAtHeight = LookAtHeight)
    {
        cam.orthographic = false;
        cam.fieldOfView = CameraFov;
        cam.nearClipPlane = 0.1f;
        cam.farClipPlane = 100f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = BackgroundColor;
        cam.allowHDR = false;
        cam.allowMSAA = true;
        cam.useOcclusionCulling = false;

        Quaternion yaw = Quaternion.Euler(0f, yawDeg, 0f);
        Vector3 toCamera = yaw * (Quaternion.Euler(-pitchDeg, 0f, 0f) * Vector3.forward);
        cam.transform.position = new Vector3(0f, lookAtHeight, 0f) + toCamera * distance;
        cam.transform.rotation = Quaternion.LookRotation(-toCamera, Vector3.up);

        if (rig != null && rig.lightRig != null) rig.lightRig.localRotation = yaw;
        if (rig != null) SetFog(distance);
    }

    /// <summary>The floor fades into the background a few metres behind the avatar.</summary>
    static void SetFog(float cameraDistance)
    {
        RenderSettings.fogStartDistance = cameraDistance + 2.0f;
        RenderSettings.fogEndDistance = cameraDistance + 8.0f;
    }

    /// <summary>Puts the floor arrow in front of the avatar, pointing where the chest faces.</summary>
    public static void UpdateArrow(Rig rig, FinalAvatar avatar)
    {
        if (rig == null || rig.arrow == null || avatar == null) return;
        Vector3 f = avatar.HorizontalForward();
        Vector3 hips = avatar.hips.position;
        rig.arrow.position = new Vector3(hips.x, 0.006f, hips.z) + f * 0.42f;
        rig.arrow.rotation = Quaternion.LookRotation(f, Vector3.up);
    }
}

/// <summary>
/// A humanoid character driven by the course project's own retargeting code:
/// BlazePoseSkeletonBuilder.BuildHumanoidMapping + BlazeDataExtraction.UpdateBlazePose
/// are called as they are (nothing of the retargeting math is re-implemented).
///
/// Two things are added around that call, both simple and independent of the math:
///  1. FitToClip: the avatar is scaled so its leg length equals the person's leg
///     length in the clip (the earlier assignment used hand-tuned numbers for this:
///     character scale 4 and human_size_scale 5).
///  2. Grounding (optional): after posing, the whole avatar is moved straight up or
///     down so its lowest sole is at the height of the lowest foot landmark of the
///     CSV frame. Without it the feet float or sink a few centimetres whenever the
///     estimated leg length of a frame differs from the avatar's fixed bones.
/// </summary>
public class FinalAvatar
{
    public GameObject root;
    public Actor actor;
    public Animator animator;
    public Transform hips;
    public BlazeDataExtraction driver;          // course component, used only for its public methods
    public BlazePoseSkeletonBuilder skeleton;   // BlazePose index -> Actor bone index

    readonly List<Transform> soleBones = new List<Transform>();
    readonly List<float> soleRestHeights = new List<float>();   // at avatar scale 1
    float restLegLength;                                         // at avatar scale 1

    public float Scale { get { return root.transform.localScale.x; } }

    public static FinalAvatar Spawn(GameObject prefab, Transform parent)
    {
        if (prefab == null) throw new ArgumentNullException("prefab", "Avatar prefab is missing.");

        var a = new FinalAvatar();
        a.root = UnityEngine.Object.Instantiate(prefab);
        a.root.name = "FinalAvatar";
        a.root.transform.SetParent(parent, false);
        a.root.transform.localPosition = Vector3.zero;
        a.root.transform.localRotation = Quaternion.identity;
        a.root.transform.localScale = Vector3.one;

        a.animator = a.root.GetComponentInChildren<Animator>();
        if (a.animator == null || !a.animator.isHuman)
            throw new Exception("Avatar '" + prefab.name + "' has no Humanoid Animator.");
        a.hips = a.animator.GetBoneTransform(HumanBodyBones.Hips);
        if (a.hips == null)
            throw new Exception("Animator.GetBoneTransform(Hips) returned null for '" + prefab.name + "'.");

        foreach (var smr in a.root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            smr.updateWhenOffscreen = true;
            smr.quality = SkinQuality.Bone4;
            // The batch renderer poses and renders many times inside ONE editor frame.
            // Without this flag Unity reuses the skinning matrices of an earlier render
            // and the mesh shows an old pose although the bones have moved.
            smr.forceMatrixRecalculationPerRender = true;
        }

        // Actor = the course project's bone list. Disabled so it does not draw its
        // cyan debug skeleton over the character; its Bones array is all we need.
        a.actor = a.root.GetComponent<Actor>();
        if (a.actor == null) a.actor = a.root.AddComponent<Actor>();
        a.actor.enabled = false;
        a.actor.DrawSkeleton = false;
        a.actor.ExtractSkeleton();
        // UpdateBlazePose moves Character.Bones[2] as the pelvis. With the Mixamo
        // characters of this project Bones = [root, mesh, Hips, ...]. If another
        // character orders its children differently, rebuild the list so that
        // index 2 is the Hips bone again.
        if (a.actor.Bones.Length < 3 || a.actor.Bones[2].Transform != a.hips)
        {
            var pad = new GameObject("FinalBonePad").transform;
            pad.SetParent(a.root.transform, false);
            pad.SetSiblingIndex(0);
            var list = new List<Transform> { a.root.transform, pad };
            list.AddRange(a.hips.GetComponentsInChildren<Transform>(true));
            a.actor.ExtractSkeleton(list.ToArray());
            if (a.actor.Bones.Length < 3 || a.actor.Bones[2].Transform != a.hips)
                throw new Exception("Could not arrange Actor.Bones so that Bones[2] is the Hips bone.");
        }

        a.skeleton = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        a.skeleton.BuildHumanoidMapping(a.actor, a.animator);
        if (a.skeleton.boneMap.Count < 13)
            throw new Exception("Humanoid mapping incomplete: only " + a.skeleton.boneMap.Count + " bones mapped.");

        // rest (T-pose) measurements at scale 1
        Transform lu = a.animator.GetBoneTransform(HumanBodyBones.LeftUpperLeg);
        Transform ll = a.animator.GetBoneTransform(HumanBodyBones.LeftLowerLeg);
        Transform lf = a.animator.GetBoneTransform(HumanBodyBones.LeftFoot);
        Transform ru = a.animator.GetBoneTransform(HumanBodyBones.RightUpperLeg);
        Transform rl = a.animator.GetBoneTransform(HumanBodyBones.RightLowerLeg);
        Transform rf = a.animator.GetBoneTransform(HumanBodyBones.RightFoot);
        a.restLegLength = 0.5f * (
            Vector3.Distance(lu.position, ll.position) + Vector3.Distance(ll.position, lf.position) +
            Vector3.Distance(ru.position, rl.position) + Vector3.Distance(rl.position, rf.position));
        float floorY = a.root.transform.position.y;
        foreach (HumanBodyBones b in new[] { HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot, HumanBodyBones.LeftToes, HumanBodyBones.RightToes })
        {
            Transform t = a.animator.GetBoneTransform(b);
            if (t == null) continue;
            a.soleBones.Add(t);
            a.soleRestHeights.Add(t.position.y - floorY);
        }

        // The Animator has no controller; switch it off so nothing but our code moves the bones.
        a.animator.enabled = false;

        var driverGo = new GameObject("BlazeRetargetDriver");
        driverGo.transform.SetParent(parent, false);
        a.driver = driverGo.AddComponent<BlazeDataExtraction>();
        a.driver.enabled = false;            // we call its methods ourselves; its own play loop stays off
        a.driver.Character = a.actor;
        a.driver.skel_build_bp = a.skeleton;
        a.driver.human_size_scale = 1f;      // world units = CSV metres
        a.driver.CaptureRestPose(a.skeleton); // avatar is still in its T-pose here
        return a;
    }

    /// <summary>Leg length of the avatar at scale 1 (metres).</summary>
    public float RestLegLength { get { return restLegLength; } }

    /// <summary>Scale the avatar so that its legs are as long as the person's legs in this clip.</summary>
    public float FitToClip(FinalMotionClip clip)
    {
        float s = clip.MedianLegLength() / restLegLength;
        if (float.IsNaN(s) || s < 0.2f || s > 5f) s = 1f;
        root.transform.localScale = Vector3.one * s;
        return s;
    }

    /// <summary>Pose the avatar from one CSV frame (33 joints, CSV coordinates).</summary>
    public void Pose(Vector3[] blazePose, bool ground)
    {
        driver.UpdateBlazePose(skeleton, blazePose);   // course retargeting code

        if (!ground || soleBones.Count == 0 || blazePose.Length < 33) return;
        float s = root.transform.lossyScale.y;
        float floorY = root.transform.position.y;
        float avatarLowest = float.MaxValue;
        for (int i = 0; i < soleBones.Count; i++)
            avatarLowest = Mathf.Min(avatarLowest, soleBones[i].position.y - floorY - soleRestHeights[i] * s);
        float dataLowest = float.MaxValue;
        for (int j = 27; j <= 32; j++)   // ankles, heels, toes
            dataLowest = Mathf.Min(dataLowest, blazePose[j].y * driver.human_size_scale);
        hips.position += Vector3.up * (dataLowest - avatarLowest);
    }

    /// <summary>Direction the chest faces, projected on the floor.</summary>
    public Vector3 HorizontalForward()
    {
        Vector3 right = hips.right;
        right.y = 0f;
        if (right.sqrMagnitude < 1e-8f) return Vector3.forward;
        return Vector3.Cross(right.normalized, Vector3.up).normalized;
    }

    // BlazePose joint pairs (parent, child) whose direction the retargeting copies to the avatar.
    static readonly int[,] LimbPairs =
    {
        {11, 13}, {13, 15}, {12, 14}, {14, 16}, {23, 25}, {25, 27}, {24, 26}, {26, 28},
    };

    /// <summary>
    /// Self-check: mean angle (degrees) between each avatar limb and the same limb in the
    /// CSV frame. Close to 0 means the bones really follow the data.
    /// </summary>
    public float LimbDirectionError(Vector3[] blazePose)
    {
        float sum = 0f;
        int n = 0;
        for (int i = 0; i < LimbPairs.GetLength(0); i++)
        {
            int p = LimbPairs[i, 0], c = LimbPairs[i, 1];
            int bp, bc;
            if (!skeleton.boneMap.TryGetValue(p, out bp) || !skeleton.boneMap.TryGetValue(c, out bc)) continue;
            Vector3 avatarDir = actor.Bones[bc].Transform.position - actor.Bones[bp].Transform.position;
            Vector3 d = blazePose[c] - blazePose[p];
            Vector3 dataDir = new Vector3(-d.x, d.y, -d.z);   // same conversion as ConvertBlazeToUnity
            if (avatarDir.sqrMagnitude < 1e-10f || dataDir.sqrMagnitude < 1e-10f) continue;
            sum += Vector3.Angle(avatarDir, dataDir);
            n++;
        }
        return n > 0 ? sum / n : 0f;
    }

    /// <summary>Height of the lowest sole point above the floor (metres); 0 = standing on it.</summary>
    public float LowestSoleHeight()
    {
        float s = root.transform.lossyScale.y;
        float floorY = root.transform.position.y;
        float lowest = float.MaxValue;
        for (int i = 0; i < soleBones.Count; i++)
            lowest = Mathf.Min(lowest, soleBones[i].position.y - floorY - soleRestHeights[i] * s);
        return soleBones.Count > 0 ? lowest : 0f;
    }

    /// <summary>Viewport rectangle (0..1) covered by the avatar's bones for the given camera.</summary>
    public void ViewportBounds(Camera cam, ref Vector2 min, ref Vector2 max)
    {
        for (int i = 2; i < actor.Bones.Length; i++)
        {
            Vector3 vp = cam.WorldToViewportPoint(actor.Bones[i].Transform.position);
            min = Vector2.Min(min, vp);
            max = Vector2.Max(max, vp);
        }
    }
}
