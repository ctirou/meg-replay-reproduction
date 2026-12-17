"""Small file-system helpers."""



def ensure_dir(path):
    import os

    if not os.path.exists(path):
        os.makedirs(path)


def ensured(path):
    import os

    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    return path
