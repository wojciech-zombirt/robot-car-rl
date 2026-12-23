using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

// Car robot that learns to drive to a ball.
// Observations (4): ball bearing, ball distance, own forward speed, own turn rate
//   -> bearing + distance is exactly what a camera + detector gives on the real car.
// Actions (2, continuous): forward/back, turn left/right.
public class ChaseAgent : Agent
{
    public Transform ball;
    public float arenaHalf = 3.5f;
    public float maxSpeed = 1.0f;       // m/s
    public float maxTurnDeg = 180f;     // deg/s
    public float reachDistance = 0.45f; // centre-to-centre = touching

    Rigidbody rb;
    Rigidbody ballRb;
    float prevDist;
    float speedScale = 1f;  // domain randomisation (motors are never identical)
    float turnScale = 1f;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
        ballRb = ball.GetComponent<Rigidbody>();
    }

    Vector3 BallLocal()
    {
        Vector3 d = transform.InverseTransformPoint(ball.position);
        d.y = 0f;
        return d;
    }

    Vector3 RandomSpot()
    {
        return new Vector3(Random.Range(-arenaHalf, arenaHalf), 0f, Random.Range(-arenaHalf, arenaHalf));
    }

    public override void OnEpisodeBegin()
    {
        Transform arena = transform.parent;

        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        ballRb.linearVelocity = Vector3.zero;
        ballRb.angularVelocity = Vector3.zero;

        Vector3 rp = RandomSpot();
        Vector3 bp;
        int guard = 0;
        do { bp = RandomSpot(); guard++; } while ((bp - rp).magnitude < 2f && guard < 50);

        Vector3 robotPos = arena.position + new Vector3(rp.x, 0.1f, rp.z);
        Quaternion robotRot = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);
        transform.SetPositionAndRotation(robotPos, robotRot);
        rb.position = robotPos;
        rb.rotation = robotRot;

        Vector3 ballPos = arena.position + new Vector3(bp.x, 0.15f, bp.z);
        ball.position = ballPos;
        ballRb.position = ballPos;

        speedScale = Random.Range(0.8f, 1.2f);
        turnScale = Random.Range(0.8f, 1.2f);
        prevDist = BallLocal().magnitude;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Vector3 d = BallLocal();
        float bearing = Mathf.Atan2(d.x, d.z) / Mathf.PI;   // -1..1, 0 = straight ahead
        bearing += Random.Range(-0.01f, 0.01f);             // sensor noise
        Vector3 lv = transform.InverseTransformDirection(rb.linearVelocity);

        sensor.AddObservation(bearing);
        sensor.AddObservation(Mathf.Clamp01(d.magnitude / 10f));
        sensor.AddObservation(lv.z / maxSpeed);
        sensor.AddObservation(rb.angularVelocity.y / (maxTurnDeg * Mathf.Deg2Rad));
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        float f = Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f);
        float t = Mathf.Clamp(actions.ContinuousActions[1], -1f, 1f);

        Vector3 v = transform.forward * (f * maxSpeed * speedScale);
        rb.linearVelocity = new Vector3(v.x, rb.linearVelocity.y, v.z);
        rb.angularVelocity = new Vector3(0f, t * maxTurnDeg * turnScale * Mathf.Deg2Rad, 0f);

        float dist = BallLocal().magnitude;
        AddReward((prevDist - dist) * 0.5f);  // reward for getting closer
        AddReward(-0.001f);                   // small time penalty -> be fast
        prevDist = dist;

        if (dist < reachDistance)
        {
            AddReward(2f);
            EndEpisode();
        }
    }

    // Drive it yourself with WASD / arrows (when no trained model is attached).
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var ca = actionsOut.ContinuousActions;
        float f = 0f, t = 0f;
#if ENABLE_LEGACY_INPUT_MANAGER
        f = Input.GetAxis("Vertical");
        t = Input.GetAxis("Horizontal");
#endif
        ca[0] = f;
        ca[1] = t;
    }
}
