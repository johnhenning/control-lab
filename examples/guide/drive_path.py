from control_lab.drive import DifferentialDrive, Pose, PurePursuit


def main() -> None:
    tracker = PurePursuit([(0, 0), (5, 0)])
    drive = DifferentialDrive(track_m=0.4, wheel_limit_mps=1.2)
    pose = Pose(0, 0.15, 0.2)
    for tick in range(451):
        cmd = tracker.step(pose)  # Ideal, noiseless pose feedback
        if cmd.complete:
            break
        pose = drive.advance(pose, cmd.speed_mps, cmd.yaw_rate, 1 / 30)
    print(tick, pose, cmd.complete)


if __name__ == "__main__":
    main()
