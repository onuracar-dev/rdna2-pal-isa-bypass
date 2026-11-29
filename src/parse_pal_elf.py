#!/usr/bin/env python3
"""
Complete ELF + MessagePack PAL metadata parser/dumper for AMD RDNA 2 (gfx1031)
VK_KHR_pipeline_binary PAL ELFs (supports integer AND string map keys in .note).
"""
import struct, sys, json, os

def unpack_msgpack(buf, off=0):
    b = buf[off]; off += 1
    if b <= 0x7f: return b, off
    if b >= 0xe0: return b - 0x100, off
    if 0x80 <= b <= 0x8f:
        n = b & 0x0f
        d = {}
        for _ in range(n):
            k, off = unpack_msgpack(buf, off)
            v, off = unpack_msgpack(buf, off)
            d[k] = v
        return d, off
    if 0x90 <= b <= 0x9f:
        n = b & 0x0f
        arr = []
        for _ in range(n):
            v, off = unpack_msgpack(buf, off)
            arr.append(v)
        return arr, off
    if 0xa0 <= b <= 0xbf:
        n = b & 0x1f
        return buf[off:off+n].decode('utf-8', errors='replace'), off + n
    if b == 0xc0: return None, off
    if b == 0xc2: return False, off
    if b == 0xc3: return True, off
    if b == 0xc4: n = buf[off]; return buf[off+1:off+1+n], off+1+n
    if b == 0xc5: n = struct.unpack_from('>H', buf, off)[0]; return buf[off+2:off+2+n], off+2+n
    if b == 0xc6: n = struct.unpack_from('>I', buf, off)[0]; return buf[off+4:off+4+n], off+4+n
    if b == 0xca: return struct.unpack_from('>f', buf, off)[0], off+4
    if b == 0xcb: return struct.unpack_from('>d', buf, off)[0], off+8
    if b == 0xcc: return buf[off], off+1
    if b == 0xcd: return struct.unpack_from('>H', buf, off)[0], off+2
    if b == 0xce: return struct.unpack_from('>I', buf, off)[0], off+4
    if b == 0xcf: return struct.unpack_from('>Q', buf, off)[0], off+8
    if b == 0xd0: return struct.unpack_from('>b', buf, off)[0], off+1
    if b == 0xd1: return struct.unpack_from('>h', buf, off)[0], off+2
    if b == 0xd2: return struct.unpack_from('>i', buf, off)[0], off+4
    if b == 0xd3: return struct.unpack_from('>q', buf, off)[0], off+8
    if b == 0xd9: n = buf[off]; return buf[off+1:off+1+n].decode('utf-8', errors='replace'), off+1+n
    if b == 0xda: n = struct.unpack_from('>H', buf, off)[0]; return buf[off+2:off+2+n].decode('utf-8', errors='replace'), off+2+n
    if b == 0xdb: n = struct.unpack_from('>I', buf, off)[0]; return buf[off+4:off+4+n].decode('utf-8', errors='replace'), off+4+n
    if b == 0xdc:
        n = struct.unpack_from('>H', buf, off)[0]; off += 2
        arr = []
        for _ in range(n):
            v, off = unpack_msgpack(buf, off)
            arr.append(v)
        return arr, off
    if b == 0xdd:
        n = struct.unpack_from('>I', buf, off)[0]; off += 4
        arr = []
        for _ in range(n):
            v, off = unpack_msgpack(buf, off)
            arr.append(v)
        return arr, off
    if b == 0xde:
        n = struct.unpack_from('>H', buf, off)[0]; off += 2
        d = {}
        for _ in range(n):
            k, off = unpack_msgpack(buf, off)
            v, off = unpack_msgpack(buf, off)
            d[k] = v
        return d, off
    if b == 0xdf:
        n = struct.unpack_from('>I', buf, off)[0]; off += 4
        d = {}
        for _ in range(n):
            k, off = unpack_msgpack(buf, off)
            v, off = unpack_msgpack(buf, off)
            d[k] = v
        return d, off
    raise ValueError(f"Unknown msgpack byte 0x{b:02x} at {off-1}")

def jsonify(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            ks = f"0x{k:04x}" if isinstance(k, int) else str(k)
            out[ks] = jsonify(v)
        return out
    if isinstance(obj, list):
        return [jsonify(x) for x in obj]
    if isinstance(obj, bytes):
        return f"<bytes len={len(obj)} hex={obj[:32].hex()}>"
    return obj

def parse_elf(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'\x7fELF'
    ei_class, ei_data, ei_ver, ei_osabi, ei_abiver = struct.unpack_from('<5B', data, 4)
    e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = \
        struct.unpack_from('<HHIQQQIHHHHHH', data, 16)
    print(f"ELF: {os.path.basename(path)} ({len(data)} B) osabi={ei_osabi} type={e_type} machine={e_machine} flags=0x{e_flags:08x} (mach=0x{e_flags&0xff:02x})")
    # Read section headers
    shdrs = []
    for i in range(e_shnum):
        sh = struct.unpack_from('<IIQQQQIIQQ', data, e_shoff + i * e_shentsize)
        shdrs.append(sh)
    shstr_off = shdrs[e_shstrndx][4]
    shstr_sz  = shdrs[e_shstrndx][5]
    shstr = data[shstr_off:shstr_off+shstr_sz]
    def get_str(tbl, off):
        end = tbl.find(b'\x00', off)
        return tbl[off:end].decode('utf-8', errors='replace')
    sections = {}
    for i, sh in enumerate(shdrs):
        name = get_str(shstr, sh[0])
        sections[name] = (i, sh)
        print(f"  sec[{i}] {name:20s} type={sh[1]:2d} flags=0x{sh[2]:x} off=0x{sh[4]:x} size={sh[5]} align={sh[8]} entsize={sh[9]}")
    if '.symtab' in sections and '.strtab' in sections:
        _, sym_sh = sections['.symtab']
        _, str_sh = sections['.strtab']
        strtab = data[str_sh[4]:str_sh[4]+str_sh[5]]
        nsyms = sym_sh[5] // sym_sh[9]
        print(f"  Symbols ({nsyms}):")
        for i in range(nsyms):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from('<IBBHQQ', data, sym_sh[4] + i*24)
            sname = get_str(strtab, st_name)
            if sname:
                print(f"    [{i}] {sname:48s} shndx={st_shndx} val=0x{st_value:x} size={st_size} bind={st_info>>4} type={st_info&0xf}")
    if '.note' in sections:
        _, nsh = sections['.note']
        note = data[nsh[4]:nsh[4]+nsh[5]]
        off = 0
        while off + 12 <= len(note):
            namesz, descsz, ntype = struct.unpack_from('<III', note, off)
            off += 12
            name = note[off:off+namesz].rstrip(b'\x00').decode('utf-8', errors='replace')
            off += (namesz + 3) & ~3
            desc = note[off:off+descsz]
            off += (descsz + 3) & ~3
            print(f"  Note: name={name!r} type={ntype} descsz={descsz}")
            if ntype == 32: # NT_AMDGPU_METADATA
                meta, end_off = unpack_msgpack(desc, 0)
                print(json.dumps(jsonify(meta), indent=2))

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print('Usage: parse_pal_elf.py <pal_pipeline.elf>')
        print('Inspects ELF64 headers, sections, symbols, and amdpal MessagePack .note metadata.')
        sys.exit(0)
    parse_elf(sys.argv[1])
