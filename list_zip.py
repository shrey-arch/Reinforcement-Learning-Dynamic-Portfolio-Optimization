import zipfile
import pathlib

zpath = pathlib.Path("trained_models/ppo_portfolio_v1.zip")
if not zpath.exists():
    print("trained_models/ppo_portfolio_v1.zip not found")
else:
    with zipfile.ZipFile(zpath, "r") as z:
        print("ZIP contents:")
        for info in z.infolist():
            print(f"{info.filename}    {info.file_size} bytes")
