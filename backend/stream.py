import struct


def text_mesh(folder, name):
    # Bounded chunks keep the API responsive even for large ASCII downloads.
    if name == "ascii.stl":
        with (folder / "model.stl").open("rb") as stream:
            stream.seek(84)
            yield b"solid ReliefForge\n"
            while block := stream.read(50 * 2048):
                yield b"".join(
                    (
                        b"facet normal %.9g %.9g %.9g\n outer loop\n"
                        + b"  vertex %.9g %.9g %.9g\n" * 3
                        + b" endloop\nendfacet\n"
                    )
                    % values
                    for values in struct.iter_unpack("<12f2x", block)
                )
            yield b"endsolid ReliefForge\n"
    else:
        with (folder / "preview.bin").open("rb") as stream:
            (count,) = struct.unpack("<I", stream.read(4))
            while count:
                n = min(count, 4096)
                yield b"".join(
                    b"v %.9g %.9g %.9g\n" % v
                    for v in struct.iter_unpack("<3f", stream.read(n * 12))
                )
                count -= n
            while block := stream.read(4096 * 12):
                yield b"".join(
                    b"f %d %d %d\n" % (a + 1, b + 1, c + 1)
                    for a, b, c in struct.iter_unpack("<3I", block)
                )
