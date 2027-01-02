import multiprocessing
import os
import sys


# The 3x render already splits its work over threads. When numpy's matrix library (OpenBLAS)
# starts its own in each of them too, they get in each other's way. Set before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main():
    # torch's packages start helper processes on Linux; in the packaged app those run
    # this same program and must not open a second window
    multiprocessing.freeze_support()
    for name in ("stdout", "stderr"):       # a windowed app has none, but tqdm writes there
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if getattr(sys, "frozen", False) and sys.platform != "win32":
        import certifi                      # the build's OpenSSL looks in the wrong place
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    if sys.argv[1:2] == ["--ai-check"]:     # try out downloaded AI parts, no window
        from extralytro import aiparts
        return aiparts.check_main(*sys.argv[2:4])
    if sys.argv[1:2] == ["--ai-install"]:   # install them without the window (build test)
        from extralytro import aiparts
        return aiparts.install_main(*sys.argv[2:4])
    from studio.app import main as app_main
    return app_main()


if __name__ == "__main__":
    sys.exit(main())
