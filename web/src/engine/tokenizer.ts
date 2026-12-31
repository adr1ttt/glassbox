// Byte-level BPE, a direct port of glassbox/tokenizer.py.

// Python's \s for str patterns. JavaScript's \s differs (it lacks U+001C-001F
// and U+0085, and adds U+FEFF), so the class is spelled out.
const WS = "\\t\\n\\v\\f\\r\\u001c-\\u001f \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";

// Same alternatives, same order as SPLIT in tokenizer.py.
const SPLIT = new RegExp(
  `'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^${WS}A-Za-z0-9]+|[${WS}]+(?![^${WS}])|[${WS}]+`,
  "gu",
);

const NO_RANK = 1 << 30;

export function splitText(text: string): string[] {
  return text.match(SPLIT) ?? [];
}

export class Tokenizer {
  readonly merges: ReadonlyArray<readonly [number, number]>;
  private readonly ranks = new Map<number, number>();
  private readonly vocab: Uint8Array[] = [];
  private readonly cache = new Map<string, number[]>();
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder("utf-8");

  constructor(merges: ReadonlyArray<readonly [number, number]>) {
    this.merges = merges;
    for (let b = 0; b < 256; b++) this.vocab.push(Uint8Array.of(b));
    merges.forEach(([a, b], i) => {
      this.ranks.set(pairKey(a, b), i);
      const left = this.vocab[a], right = this.vocab[b];
      if (left === undefined || right === undefined) throw new Error(`merge ${i} refers to unknown token`);
      const bytes = new Uint8Array(left.length + right.length);
      bytes.set(left);
      bytes.set(right, left.length);
      this.vocab.push(bytes);
    });
  }

  get vocabSize(): number {
    return this.vocab.length;
  }

  encode(text: string): number[] {
    const out: number[] = [];
    for (const chunk of splitText(text)) {
      for (const id of this.encodeChunk(chunk)) out.push(id);
    }
    return out;
  }

  decode(ids: number[]): string {
    let n = 0;
    for (const id of ids) n += this.bytes(id).length;
    const buf = new Uint8Array(n);
    let o = 0;
    for (const id of ids) {
      const b = this.bytes(id);
      buf.set(b, o);
      o += b.length;
    }
    return this.decoder.decode(buf);
  }

  tokenStr(id: number): string {
    return this.decoder.decode(this.bytes(id));
  }

  tokenBytes(id: number): Uint8Array {
    return this.bytes(id);
  }

  private bytes(id: number): Uint8Array {
    const b = this.vocab[id];
    if (b === undefined) throw new RangeError(`token id ${id} out of range`);
    return b;
  }

  private encodeChunk(chunk: string): number[] {
    const hit = this.cache.get(chunk);
    if (hit !== undefined) return hit;
    let ids = Array.from(this.encoder.encode(chunk));
    while (ids.length >= 2) {
      let best = NO_RANK;
      for (let i = 0; i + 1 < ids.length; i++) {
        const r = this.ranks.get(pairKey(ids[i]!, ids[i + 1]!));
        if (r !== undefined && r < best) best = r;
      }
      if (best === NO_RANK) break;
      const [a, b] = this.merges[best]!;
      const merged: number[] = [];
      for (let i = 0; i < ids.length; i++) {
        if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) {
          merged.push(256 + best);
          i++;
        } else {
          merged.push(ids[i]!);
        }
      }
      ids = merged;
    }
    this.cache.set(chunk, ids);
    return ids;
  }
}

function pairKey(a: number, b: number): number {
  return a * 0x100000 + b;
}
