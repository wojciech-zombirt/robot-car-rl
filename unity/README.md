# ChaseRobotSim
Car robot learns to drive to a ball (Unity 6 + ML-Agents 4.1, PPO).

1. Unity Hub > Add > select this folder (Unity 6000.6.7f1). Wait for import; the scene builds itself
   (or menu Robot > Build Chase Scene). Open Assets/Scenes/Chase.unity.
2. Press Play: drive manually with WASD / arrows.
3. Train: `./setup.sh` once, then `./train.sh run1`, then press Play in Unity.
4. Results: results/run1/ChaseBall.onnx -> drag onto the robot's Behavior Parameters > Model, set Behavior Type to Inference.
   Watch with `tensorboard --logdir results`.

Obs (4): ball bearing, distance, forward speed, turn rate. Actions (2): forward, turn.
