"""Mark a v3 HEF with the SHARED_CONFIG extension so HailoRT maps its weights zero-copy (scatter-gather over the
HEF's own CCW section) instead of copying every context's config into the chip's small CMA pool.
HailoRT 5.5.0 hef.cpp: zero_copy_config_over_descs() = v3 && (shared_config || footprint flag || ccws > 512MB).
usage: hef_zero_copy.py <in.hef> <out.hef>"""
import struct, sys, xxhash
src, dst = sys.argv[1], sys.argv[2]; b = open(src, "rb").read()
HDR = ">IIIQQIQQQ"; H = struct.calcsize(HDR); assert H == 56
magic, ver, psize, xxh, ccws_pad, pad, addl, pxxh, rsv = struct.unpack(HDR, b[:H])
assert magic == 0x01484546 and ver == 3, (hex(magic), ver)
proto = b[H:H + psize]; rest = b[H + psize + pad:]; assert len(rest) == ccws_pad - pad + addl
assert pxxh == 0 or xxhash.xxh3_64_intdigest(proto) == pxxh, "proto hash layout not as expected"
full_ok = xxhash.xxh3_64_intdigest(b[H:]) == xxh
ext = bytes([0x2A, 0x02, 0x08, 32])                  # ProtoHEFHef.extensions(5) += {type_index: SHARED_CONFIG(32)}
assert ext not in proto[-64:], "already patched"
nproto = proto + ext; npad = pad - len(ext) if pad >= len(ext) else pad + 4096 - len(ext)
body = nproto + bytes(npad) + rest
hdr = struct.pack(HDR, magic, ver, len(nproto), xxhash.xxh3_64_intdigest(body) if full_ok else xxh,
                  ccws_pad - pad + npad, npad, addl, xxhash.xxh3_64_intdigest(nproto) if pxxh else 0, rsv)
assert (H + len(nproto) + npad) % 4096 == 0
open(dst, "wb").write(hdr + body); print(src.split("/")[-1], "full-hash-covered" if full_ok else "full-hash-kept", len(b), "->", H + len(body))
