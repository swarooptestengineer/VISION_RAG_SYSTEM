import os
import shutil

def set_poppler_path():
    poppler_path = r"D:\Windows_Files\swaroop_windows\VISION_RAG_SYSTEM\TOI_newspaper_recommendation_systems\Release-24.08.0-0\poppler-24.08.0\Library\bin"

    # Add to environment variables
    os.environ["PATH"] = poppler_path + os.pathsep + os.environ["PATH"]
    os.environ["POPPLER_PATH"] = poppler_path

def verify_poppler_setup():
    """
    Verify if the Poppler utilities (e.g., pdftoppm) are correctly set up in the system PATH.
    """
    poppler_executable = "pdftoppm"  # Main executable used by pdf2image

    # Check if the Poppler executable is accessible
    if shutil.which(poppler_executable):
        print("Poppler setup verified successfully.")
    else:
        raise EnvironmentError(
            "Poppler executable not found. Please ensure Poppler is installed, "
            "and POPPLER_PATH is set correctly in the environment."
        )
