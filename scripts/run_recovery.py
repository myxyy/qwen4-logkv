from qwen4_logkv.settings import load_settings

if __name__ == '__main__':
    settings = load_settings()
    from qwen4_logkv.train_recovery import main
    main(settings)
