"""Connection check: asks the scope and the generator for *IDN?."""

import sys

import generator
import scope
from settings import load_settings


# Ask both instruments for *IDN?; exit code 0 when both answer
def main() -> int:
    settings = load_settings()
    ok = True

    # 1. Oscilloscope
    try:
        session = scope.open_scope(settings["scope"])
        print(f"Oscilloscope: {scope.identify(session)}  ({session.resource_name})")
        session.close()
    except Exception as error:
        print(f"Oscilloscope: NOT FOUND - {error}")
        ok = False

    # 2. Generator
    try:
        port = generator.open_generator(settings["generator"])
        answer = generator.identify(port)
        print(f"Generator:    {answer or 'no answer'}  ({port.port})")
        port.close()
        ok = ok and bool(answer)
    except Exception as error:
        print(f"Generator:    NOT FOUND - {error}")
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
