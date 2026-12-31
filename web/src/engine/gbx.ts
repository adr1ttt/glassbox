// Reader for the .gbx format written by glassbox/export.py.

export interface GbxTensorInfo {
  name: string;
  shape: number[];
  offset: number; // bytes from the start of the data section
  size: number; // elements
}

export interface GbxHeader {
  format: number;
  dtype: string;
  config: {
    vocab_size: number;
    n_ctx: number;
    d_model: number;
    n_layers: number;
    n_heads: number;
    d_mlp: number;
    [key: string]: unknown;
  };
  tokenizer: { type: string; merges: [number, number][] };
  meta: Record<string, unknown>;
  tensors: GbxTensorInfo[];
}

export interface GbxFile {
  header: GbxHeader;
  tensors: Map<string, { shape: number[]; data: Float32Array }>;
}

const MAGIC = "GBX1";

/** Parse only the JSON header. Cheap; used on the main thread for the tokenizer. */
export function readHeader(buf: ArrayBuffer): { header: GbxHeader; dataStart: number } {
  if (buf.byteLength < 8) throw new Error("gbx: file too short");
  const bytes = new Uint8Array(buf);
  const magic = String.fromCharCode(bytes[0]!, bytes[1]!, bytes[2]!, bytes[3]!);
  if (magic !== MAGIC) throw new Error(`gbx: bad magic ${JSON.stringify(magic)}`);
  const len = new DataView(buf).getUint32(4, true);
  if (8 + len > buf.byteLength) throw new Error("gbx: header runs past end of file");
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len))) as GbxHeader;
  if (header.format !== 1) throw new Error(`gbx: unsupported format ${header.format}`);
  if (header.dtype !== "f16") throw new Error(`gbx: unsupported dtype ${header.dtype}`);
  const dataStart = Math.ceil((8 + len) / 8) * 8;
  return { header, dataStart };
}

export function parseGbx(buf: ArrayBuffer): GbxFile {
  const { header, dataStart } = readHeader(buf);
  const tensors = new Map<string, { shape: number[]; data: Float32Array }>();
  for (const t of header.tensors) {
    const start = dataStart + t.offset;
    if (start % 2 !== 0 || start + t.size * 2 > buf.byteLength) {
      throw new Error(`gbx: tensor ${t.name} is out of bounds`);
    }
    const expected = t.shape.reduce((a, b) => a * b, 1);
    if (expected !== t.size) throw new Error(`gbx: tensor ${t.name} size does not match its shape`);
    tensors.set(t.name, { shape: t.shape, data: f16ToF32(new Uint16Array(buf, start, t.size)) });
  }
  return { header, tensors };
}

let f16Table: Float32Array | null = null;

function table(): Float32Array {
  if (f16Table) return f16Table;
  const out = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    let v: number;
    if (exp === 0) v = frac * 2 ** -24;
    else if (exp === 31) v = frac ? NaN : Infinity;
    else v = (1 + frac / 1024) * 2 ** (exp - 15);
    out[h] = sign * v;
  }
  return (f16Table = out);
}

export function f16ToF32(src: Uint16Array): Float32Array {
  const t = table();
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = t[src[i]!]!;
  return out;
}
