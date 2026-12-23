#if UNITY_EDITOR
using System.IO;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Builds the whole simulation scene for you: 8 arenas, each with a car + ball.
// Runs automatically the first time the project opens; or use menu Robot > Build Chase Scene.
public static class BuildChaseScene
{
    const string ScenePath = "Assets/Scenes/Chase.unity";

    [InitializeOnLoadMethod]
    static void AutoBuild()
    {
        if (!File.Exists(ScenePath))
            EditorApplication.delayCall += () =>
            {
                if (!EditorApplication.isPlayingOrWillChangePlaymode && !File.Exists(ScenePath)) Build();
            };
    }

    static Material Mat(string name, Color c)
    {
        Directory.CreateDirectory("Assets/Materials");
        string p = "Assets/Materials/" + name + ".mat";
        var m = AssetDatabase.LoadAssetAtPath<Material>(p);
        if (m == null)
        {
            var sh = Shader.Find("Universal Render Pipeline/Lit");
            if (sh == null) sh = Shader.Find("Standard");
            m = new Material(sh);
            AssetDatabase.CreateAsset(m, p);
        }
        m.color = c;
        EditorUtility.SetDirty(m);
        return m;
    }

    static GameObject Prim(PrimitiveType type, string name, Transform parent, Vector3 pos, Vector3 scale, Material mat, bool keepCollider)
    {
        var go = GameObject.CreatePrimitive(type);
        go.name = name;
        go.transform.SetParent(parent, false);
        go.transform.localPosition = pos;
        go.transform.localScale = scale;
        go.GetComponent<Renderer>().sharedMaterial = mat;
        if (!keepCollider) Object.DestroyImmediate(go.GetComponent<Collider>());
        return go;
    }

    [MenuItem("Robot/Build Chase Scene")]
    public static void Build()
    {
        var floorM = Mat("Floor", new Color(0.25f, 0.28f, 0.32f));
        var wallM = Mat("Wall", new Color(0.8f, 0.8f, 0.85f));
        var robotM = Mat("Robot", new Color(0.15f, 0.45f, 0.9f));
        var wheelM = Mat("Wheel", new Color(0.05f, 0.05f, 0.05f));
        var noseM = Mat("Nose", new Color(0.9f, 0.1f, 0.1f));
        var ballM = Mat("Ball", new Color(1f, 0.55f, 0.05f));

        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

        int cols = 4, rows = 2;
        float spacing = 10f;
        for (int i = 0; i < cols * rows; i++)
        {
            var origin = new Vector3((i % cols) * spacing, 0f, (i / cols) * spacing);
            MakeArena(i, origin, floorM, wallM, robotM, wheelM, noseM, ballM);
        }

        var cam = Camera.main;
        if (cam != null)
        {
            cam.transform.position = new Vector3((cols - 1) * spacing / 2f, 34f, (rows - 1) * spacing / 2f - 14f);
            cam.transform.LookAt(new Vector3((cols - 1) * spacing / 2f, 0f, (rows - 1) * spacing / 2f));
        }

        Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        AssetDatabase.SaveAssets();
        Debug.Log("Chase scene built: " + ScenePath + ". Press Play, drive with WASD/arrows.");
    }

    static void MakeArena(int i, Vector3 origin, Material floorM, Material wallM, Material robotM, Material wheelM, Material noseM, Material ballM)
    {
        var arena = new GameObject("Arena_" + i);
        arena.transform.position = origin;
        var a = arena.transform;

        Prim(PrimitiveType.Cube, "Floor", a, new Vector3(0, -0.1f, 0), new Vector3(8.2f, 0.2f, 8.2f), floorM, true);
        Prim(PrimitiveType.Cube, "WallE", a, new Vector3(4.1f, 0.25f, 0), new Vector3(0.2f, 0.5f, 8.6f), wallM, true);
        Prim(PrimitiveType.Cube, "WallW", a, new Vector3(-4.1f, 0.25f, 0), new Vector3(0.2f, 0.5f, 8.6f), wallM, true);
        Prim(PrimitiveType.Cube, "WallN", a, new Vector3(0, 0.25f, 4.1f), new Vector3(8.6f, 0.5f, 0.2f), wallM, true);
        Prim(PrimitiveType.Cube, "WallS", a, new Vector3(0, 0.25f, -4.1f), new Vector3(8.6f, 0.5f, 0.2f), wallM, true);

        // Ball
        var ball = Prim(PrimitiveType.Sphere, "Ball", a, new Vector3(2f, 0.15f, 2f), Vector3.one * 0.3f, ballM, true);
        var ballRb = ball.AddComponent<Rigidbody>();
        ballRb.mass = 0.1f;
        ballRb.linearDamping = 0.5f;
        ballRb.angularDamping = 0.5f;

        // Robot: empty root (scale 1) + visual children
        var robot = new GameObject("Robot");
        robot.transform.SetParent(a, false);
        robot.transform.localPosition = new Vector3(-2f, 0.1f, -2f);
        var box = robot.AddComponent<BoxCollider>();
        box.size = new Vector3(0.3f, 0.12f, 0.4f);
        var rb = robot.AddComponent<Rigidbody>();
        rb.mass = 1f;
        rb.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
        rb.interpolation = RigidbodyInterpolation.Interpolate;

        var rt = robot.transform;
        Prim(PrimitiveType.Cube, "Body", rt, Vector3.zero, new Vector3(0.3f, 0.12f, 0.4f), robotM, false);
        Prim(PrimitiveType.Cube, "Nose", rt, new Vector3(0, 0.02f, 0.2f), new Vector3(0.1f, 0.05f, 0.06f), noseM, false);
        foreach (var sx in new[] { -1f, 1f })
            foreach (var sz in new[] { -1f, 1f })
            {
                var w = Prim(PrimitiveType.Cylinder, "Wheel", rt, new Vector3(sx * 0.17f, -0.03f, sz * 0.13f), new Vector3(0.12f, 0.025f, 0.12f), wheelM, false);
                w.transform.localRotation = Quaternion.Euler(0, 0, 90);
            }

        var agent = robot.AddComponent<ChaseAgent>();   // auto-adds BehaviorParameters
        agent.ball = ball.transform;
        agent.MaxStep = 1500;                            // ~30 s per attempt

        var bp = robot.GetComponent<BehaviorParameters>();
        bp.BehaviorName = "ChaseBall";
        bp.BrainParameters.VectorObservationSize = 4;
        bp.BrainParameters.NumStackedVectorObservations = 1;
        bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(2);

        var dr = robot.AddComponent<DecisionRequester>();
        dr.DecisionPeriod = 5;
    }
}
#endif
