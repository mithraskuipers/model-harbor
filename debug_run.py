import runpy, traceback
try:
    runpy.run_path("app.py", run_name="__main__")
except BaseException:
    traceback.print_exc()
