#!/usr/bin/env python3
"""
Issue #1 — Windows RDNA 2 (gfx1031) PAL ELF Splicer for VK_KHR_pipeline_binary!
Supports full MessagePack encode/decode with BOTH string and integer map keys
(required for gfx1031 amdpal v3.6 `.registers` integer offsets 0x2e42..).

Usage:
  python pal_splice_gfx1031.py <template_captured.elf> <out_spliced.elf> [--wgp-mode 0|1] [--text native.text.bin]
"""
import argparse, os, struct, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---- Complete MessagePack Decoder & Encoder (preserves int vs str map keys!) ----
def unpack_mp(buf: bytes, off: int = 0):
    b = buf[off]; off += 1
    if b <= 0x7f: return b, off
    if b >= 0xe0: return b - 0x100, off
    if 0x80 <= b <= 0x8f:
        n = b & 0x0f
        d = {}
        for _ in range(n):
            k, off = unpack_mp(buf, off)
            v, off = unpack_mp(buf, off)
            d[k] = v
        return d, off
    if 0x90 <= b <= 0x9f:
        n = b & 0x0f
        arr = []
        for _ in range(n):
            v, off = unpack_mp(buf, off)
            arr.append(v)
        return arr, off
    if 0xa0 <= b <= 0xbf:
        n = b & 0x1f
        return buf[off:off+n].decode("utf-8"), off + n
    if b == 0xc0: return None, off
    if b == 0xc2: return False, off
    if b == 0xc3: return True, off
    if b == 0xc4: n = buf[off]; return buf[off+1:off+1+n], off + 1 + n
    if b == 0xc5: n = struct.unpack_from(">H", buf, off)[0]; return buf[off+2:off+2+n], off + 2 + n
    if b == 0xc6: n = struct.unpack_from(">I", buf, off)[0]; return buf[off+4:off+4+n], off + 4 + n
    if b == 0xca: return struct.unpack_from(">f", buf, off)[0], off + 4
    if b == 0xcb: return struct.unpack_from(">d", buf, off)[0], off + 8
    if b == 0xcc: return buf[off], off + 1
    if b == 0xcd: return struct.unpack_from(">H", buf, off)[0], off + 2
    if b == 0xce: return struct.unpack_from(">I", buf, off)[0], off + 4
    if b == 0xcf: return struct.unpack_from(">Q", buf, off)[0], off + 8
    if b == 0xd0: return struct.unpack_from(">b", buf, off)[0], off + 1
    if b == 0xd1: return struct.unpack_from(">h", buf, off)[0], off + 2
    if b == 0xd2: return struct.unpack_from(">i", buf, off)[0], off + 4
    if b == 0xd3: return struct.unpack_from(">q", buf, off)[0], off + 8
    if b == 0xd9: n = buf[off]; return buf[off+1:off+1+n].decode("utf-8"), off + 1 + n
    if b == 0xda: n = struct.unpack_from(">H", buf, off)[0]; return buf[off+2:off+2+n].decode("utf-8"), off + 2 + n
    if b == 0xdb: n = struct.unpack_from(">I", buf, off)[0]; return buf[off+4:off+4+n].decode("utf-8"), off + 4 + n
    if b == 0xdc:
        n = struct.unpack_from(">H", buf, off)[0]; off += 2
        arr = []
        for _ in range(n):
            v, off = unpack_mp(buf, off)
            arr.append(v)
        return arr, off
    if b == 0xdd:
        n = struct.unpack_from(">I", buf, off)[0]; off += 4
        arr = []
        for _ in range(n):
            v, off = unpack_mp(buf, off)
            arr.append(v)
        return arr, off
    if b == 0xde:
        n = struct.unpack_from(">H", buf, off)[0]; off += 2
        d = {}
        for _ in range(n):
            k, off = unpack_mp(buf, off)
            v, off = unpack_mp(buf, off)
            d[k] = v
        return d, off
    if b == 0xdf:
        n = struct.unpack_from(">I", buf, off)[0]; off += 4
        d = {}
        for _ in range(n):
            k, off = unpack_mp(buf, off)
            v, off = unpack_mp(buf, off)
            d[k] = v
        return d, off
    raise ValueError(f"Unknown msgpack byte 0x{b:02x} at {off-1}")


def pack_mp(v, out: bytearray):
    if v is None:
        out.append(0xc0)
    elif isinstance(v, bool):
        out.append(0xc3 if v else 0xc2)
    elif isinstance(v, int):
        if v >= 0:
            if v <= 0x7f: out.append(v)
            elif v <= 0xff: out.extend(struct.pack(">BB", 0xcc, v))
            elif v <= 0xffff: out.extend(struct.pack(">BH", 0xcd, v))
            elif v <= 0xffffffff: out.extend(struct.pack(">BI", 0xce, v))
            else: out.extend(struct.pack(">BQ", 0xcf, v))
        else:
            if v >= -32: out.append(v & 0xff)
            elif v >= -128: out.extend(struct.pack(">Bb", 0xd0, v))
            elif v >= -32768: out.extend(struct.pack(">Bh", 0xd1, v))
            elif v >= -2147483648: out.extend(struct.pack(">Bi", 0xd2, v))
            else: out.extend(struct.pack(">Bq", 0xd3, v))
    elif isinstance(v, float):
        out.extend(struct.pack(">Bd", 0xcb, v))
    elif isinstance(v, str):
        raw = v.encode("utf-8")
        n = len(raw)
        if n <= 31: out.append(0xa0 | n)
        elif n <= 0xff: out.extend(struct.pack(">BB", 0xd9, n))
        elif n <= 0xffff: out.extend(struct.pack(">BH", 0xda, n))
        else: out.extend(struct.pack(">BI", 0xdb, n))
        out.extend(raw)
    elif isinstance(v, (bytes, bytearray)):
        n = len(v)
        if n <= 0xff: out.extend(struct.pack(">BB", 0xc4, n))
        elif n <= 0xffff: out.extend(struct.pack(">BH", 0xc5, n))
        else: out.extend(struct.pack(">BI", 0xc6, n))
        out.extend(v)
    elif isinstance(v, list):
        n = len(v)
        if n <= 15: out.append(0x90 | n)
        elif n <= 0xffff: out.extend(struct.pack(">BH", 0xdc, n))
        else: out.extend(struct.pack(">BI", 0xdd, n))
        for item in v:
            pack_mp(item, out)
    elif isinstance(v, dict):
        n = len(v)
        if n <= 15: out.append(0x80 | n)
        elif n <= 0xffff: out.extend(struct.pack(">BH", 0xde, n))
        else: out.extend(struct.pack(">BI", 0xdf, n))
        for k, val in v.items():
            pack_mp(k, out)
            pack_mp(val, out)
    else:
        raise TypeError(f"Unsupported msgpack type: {type(v)}")


def fnv1a64(data: bytes) -> int:
    h = 1469598103934665603
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xffffffffffffffff
    return h


def splice_pal_elf(template_elf_path: str, out_elf_path: str, wgp_mode: bool = False, text_bin_path: str | None = None):
    raw = Path(template_elf_path).read_bytes()
    assert raw[:4] == b"\x7fELF", "not ELF"
    header = bytearray(raw[:64])
    e_shoff = struct.unpack_from("<Q", raw, 40)[0]
    e_flags = struct.unpack_from("<I", raw, 48)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    assert e_shentsize == 64

    sections = []
    sec_data = []
    for i in range(e_shnum):
        sh = list(struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * 64))
        off, sz = sh[4], sh[5]
        sections.append(sh)
        sec_data.append(bytearray(raw[off:off + sz]))

    shstr = bytes(sec_data[e_shstrndx])
    sec_names = []
    for sh in sections:
        end = shstr.find(b"\x00", sh[0])
        sec_names.append(shstr[sh[0]:end].decode("utf-8"))

    idx_text = sec_names.index(".text")
    idx_note = sec_names.index(".note")
    idx_sym  = sec_names.index(".symtab")
    idx_str  = sec_names.index(".strtab")

    # 1. Decode PAL MessagePack note to discover exact set0_sgpr & user_sgprs!
    note_raw = bytes(sec_data[idx_note])
    parsed_notes = []
    pos = 0
    pal_meta = None
    while pos + 12 <= len(note_raw):
        ns, ds, ntype = struct.unpack_from("<III", note_raw, pos)
        pos += 12
        name = note_raw[pos:pos + ns]
        pos += (ns + 3) & ~3
        desc = note_raw[pos:pos + ds]
        pos += (ds + 3) & ~3
        if ntype == 32:
            pal_meta, _ = unpack_mp(desc, 0)
            parsed_notes.append((ntype, name, None))
        else:
            parsed_notes.append((ntype, name, desc))
    assert pal_meta is not None, "Missing NT_AMDGPU_METADATA note (type 32)"

    pipe = pal_meta["amdpal.pipelines"][0]
    cs = pipe[".hardware_stages"][".cs"]
    user_data_limit = pipe[".user_data_limit"]
    reg_map = cs[".user_data_reg_map"]
    user_sgprs = cs[".user_sgprs"]

    # Set 0 pointer sits at descriptor_slot = user_data_limit - 1 in reg_map!
    descriptor_slot = user_data_limit - 1
    set0_sgpr = None
    for idx, val in enumerate(reg_map):
        if val == descriptor_slot:
            set0_sgpr = idx
            break
    if set0_sgpr is None:
        raise RuntimeError(f"Could not find descriptor_slot={descriptor_slot} in reg_map={reg_map[:16]}")

    print(f"[SPLICE] Template PAL ELF: e_flags=0x{e_flags:08x} (mach=0x{e_flags&0xff:02x}) | "
          f"user_data_limit={user_data_limit} -> set0_sgpr=s{set0_sgpr}, user_sgprs={user_sgprs} "
          f"(wg_x=s{user_sgprs}, wg_y=s{user_sgprs+1})", flush=True)

    # 2. Load pre-assembled .text OR assemble hand-written gfx1031 PAL ISA via amd_comgr!
    if text_bin_path:
        new_text = Path(text_bin_path).read_bytes()
        print(f"[SPLICE] Loaded pre-assembled native gfx1031 machine code: {len(new_text)} B from {text_bin_path} (replaces {len(sec_data[idx_text])} B LLPC .text)", flush=True)
    else:
        import compile_gfx1031_isa as isa_gen
        asm_src = isa_gen.generate_native_gfx1031_pal_asm(set0_sgpr=set0_sgpr, user_sgprs=user_sgprs)
        rel_elf = isa_gen.comgr_assemble_gfx1031(asm_src)
        new_text = isa_gen.extract_elf_text(rel_elf)
        print(f"[SPLICE] Assembled native gfx1031 DP4A GEMM machine code: {len(new_text)} bytes (replaces {len(sec_data[idx_text])} B LLPC .text)", flush=True)

    # 3. Replace .text and update _amdgpu_cs_main symbol size in .symtab!
    sec_data[idx_text] = bytearray(new_text)
    sym_bytes = sec_data[idx_sym]
    strtab = bytes(sec_data[idx_str])
    updated_sym = False
    for off in range(0, len(sym_bytes), 24):
        st_name, st_info, st_other, st_shndx, st_val, st_sz = struct.unpack_from("<IBBHQQ", sym_bytes, off)
        end = strtab.find(b"\x00", st_name)
        sname = strtab[st_name:end].decode("utf-8", errors="replace")
        if sname == "_amdgpu_cs_main" and st_shndx == idx_text:
            struct.pack_into("<Q", sym_bytes, off + 16, len(new_text))
            updated_sym = True
    assert updated_sym, "Could not locate _amdgpu_cs_main in .symtab"

    # 4. Update PAL metadata for our hand-written gfx1031 kernel!
    cs[".vgpr_count"] = 64
    cs[".sgpr_count"] = 48
    cs[".lds_size"] = 12288
    cs[".scratch_memory_size"] = 0
    cs[".scratch_en"] = False
    cs[".wgp_mode"] = bool(wgp_mode)
    cs[".threadgroup_dimensions"] = [128, 1, 1]
    cs[".wavefront_size"] = 32
    cr = pipe[".compute_registers"]
    cr[".tgid_x_en"] = True
    cr[".tgid_y_en"] = True
    cr[".tgid_z_en"] = False
    cr[".tg_size_en"] = False
    cr[".tidig_comp_cnt"] = 0

    h64 = fnv1a64(new_text)
    cs[".checksum_value"] = h64 & 0xffffffff
    orig_hash = pipe.get(".internal_pipeline_hash", [0, 0])
    pipe[".internal_pipeline_hash"] = [h64, (orig_hash[1] ^ 0x52444e4132) & 0xffffffffffffffff]

    # Re-encode .note section!
    new_note = bytearray()
    for ntype, name, desc in parsed_notes:
        if ntype == 32:
            mp_buf = bytearray()
            pack_mp(pal_meta, mp_buf)
            desc = bytes(mp_buf)
        new_note.extend(struct.pack("<III", len(name), len(desc), ntype))
        new_note.extend(name)
        while len(new_note) % 4: new_note.append(0)
        new_note.extend(desc)
        while len(new_note) % 4: new_note.append(0)
    sec_data[idx_note] = new_note

    # 5. Rebuild valid ELF64 with exact section alignments!
    out = bytearray(header)
    for i in range(1, e_shnum):
        align = max(sections[i][8], 1)
        pad = (-len(out)) % align
        if pad: out.extend(b"\x00" * pad)
        sections[i][4] = len(out)
        sections[i][5] = len(sec_data[i])
        out.extend(sec_data[i])
    while len(out) % 8: out.append(0)
    struct.pack_into("<Q", out, 40, len(out))  # e_shoff
    for sh in sections:
        out.extend(struct.pack("<IIQQQQIIQQ", *sh))

    Path(out_elf_path).write_bytes(out)
    print(f"[SPLICE] Wrote spliced gfx1031 PAL ELF: {out_elf_path} ({len(out)} B) | "
          f"VGPR=64 SGPR=48 LDS=12288 Scratch=0 wgp_mode={wgp_mode}!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Splice native gfx1031 ISA into an AMD Adrenalin PAL ELF64.")
    ap.add_argument("template", help="Captured template PAL ELF64 path")
    ap.add_argument("out", help="Output spliced PAL ELF64 path")
    ap.add_argument("--wgp-mode", type=int, default=0, choices=[0, 1], help="0 = CU mode (fast), 1 = WGP mode")
    ap.add_argument("--text", default=None, help="Optional pre-assembled .text binary (skips amd_comgr)")
    args = ap.parse_args()
    splice_pal_elf(args.template, args.out, wgp_mode=bool(args.wgp_mode), text_bin_path=args.text)
