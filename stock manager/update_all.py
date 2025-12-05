import subprocess


def run(cmd: str):
    print(f"\n=== {cmd} ===")
    subprocess.run(cmd, shell=True, check=True)


if __name__ == "__main__":
    # If you want to retrain periodically (e.g., weekly), you can manually run:
    # python train_models.py
    #
    # For daily updates, just export fresh data:
    run("python export_stock_data.py")

    print("\n✔ Update complete. Refresh your dashboard in the browser.")
