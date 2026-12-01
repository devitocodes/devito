from contextlib import suppress
from os import listdir, path
from shutil import rmtree

from . import configuration


def main():
    cache_dir = configuration['cache-dir']
    for i in listdir(cache_dir):
        if i.startswith('codepy-uid') or i.startswith('jitcache-uid'):
            with suppress(Exception):
                target = path.join(cache_dir, i)
                rmtree(target)


if __name__ == '__main__':
    main()
