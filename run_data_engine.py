import yaml
import asyncio
import signal
import sys
import os
import logging

# Add the current directory to the path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_engine import create_data_engine

def expand_env_vars(value):
    """Replace ${VAR} with environment variable"""
    if isinstance(value, str):
        # Pattern to match ${VAR}
        import re
        pattern = r'\$\{([^}]+)\}'
        def replace(match):
            var_name = match.group(1)
            return os.getenv(var_name, match.group(0))  # return original if not found
        return re.sub(pattern, replace, value)
    return value

def expand_config(config):
    """Recursively expand environment variables in config"""
    if isinstance(config, dict):
        return {k: expand_config(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [expand_config(i) for i in config]
    else:
        return expand_env_vars(config)

async def main():
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Expand environment variables
    config = expand_config(config)

    # Setup logging to see output
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Create and start data engine
    engine = create_data_engine(config)
    await engine.start()

    print(f"Data Engine started for {len(engine.symbols)} symbols: {engine.symbols}")

    # Wait until interrupted
    try:
        while True:
            await asyncio.sleep(3600)  # sleep for an hour at a time
    except asyncio.CancelledError:
        pass
    finally:
        await engine.stop()
        print("Data Engine stopped.")

if __name__ == "__main__":
    # Handle shutdown gracefully
    loop = asyncio.get_event_loop()
    main_task = loop.create_task(main())

    def signal_handler():
        main_task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)

    try:
        loop.run_until_complete(main_task)
    except asyncio.CancelledError:
        pass
    finally:
        loop.close()
