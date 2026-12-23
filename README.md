# Robot car RL
Training simulations for a small camera robot car (Arduino Uno + ESP32-CAM).

## soccer/
A 2D soccer environment (Gymnasium) where the car only observes what its camera could see.
A small neural network is evolved with PyGAD to push the ball into the goal.

    pip install numpy gymnasium pygad opencv-python
    cd soccer
    python evolve_soccer.py

## unity/
A training setup for driving to a ball (Unity 6, ML-Agents, PPO). See [unity/README.md](unity/README.md).

Built with help from AI assistants.
