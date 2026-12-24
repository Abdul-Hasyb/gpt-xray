// GPT X-Ray in the browser: the same model as gpt_xray/model.py, one token at a time, keeping everything it looks at.
(function (root) {
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

  class Tokenizer {
    constructor(pieces, merges) {
      this.pieces = pieces; this.id = new Map(pieces.map((p, i) => [p, i])); this.rank = new Map(merges.map(([a, b], i) => [a + '\u0000' + b, i]));
    }
    encode(text) {
      return (text.match(/ ?[A-Za-z']+| ?[0-9]+| ?[^\sA-Za-z0-9']+|\s/g) || []).flatMap(w => {
        const parts = [...w].filter(c => this.id.has(c));
        for (;;) { // glue the earliest-learned pair first
          let best = -1, rank = Infinity;
          for (let i = 0; i + 1 < parts.length; i++) { const r = this.rank.get(parts[i] + '\u0000' + parts[i + 1]) ?? Infinity; if (r < rank) { rank = r; best = i } }
          if (best < 0) break; parts.splice(best, 2, parts[best] + parts[best + 1]);
        }
        return parts.map(p => this.id.get(p));
      });
    }
    decode(ids) { return ids.map(i => this.pieces[i]).join('') }
  }

  class TinyGPT {
    constructor(file) {
      const c = this.c = file.config, w = this.w = {};
      for (const [name, t] of Object.entries(file.weights)) { // one byte per weight -> numbers
        const q = new Int8Array(bytes(t.data).buffer), scale = new Float32Array(bytes(t.scale).buffer), n = q.length / scale.length, out = new Float32Array(q.length);
        for (let i = 0; i < q.length; i++) out[i] = q[i] * scale[i / n | 0]; w[name] = out;
      }
      this.tok = new Tokenizer(file.pieces, file.merges); this.clear();
    }
    clear() { this.t = 0; this.keys = Array.from({ length: this.c.layers }, () => []); this.values = this.keys.map(() => []) }
    mul(W, x, rows) { // W x
      const n = x.length, y = new Float32Array(rows);
      for (let r = 0, o = 0; r < rows; r++) { let s = 0; for (let i = 0; i < n; i++) s += W[o++] * x[i]; y[r] = s } return y;
    }
    norm(scale, x) { let s = 0; for (const v of x) s += v * v; s = 1 / Math.sqrt(s / x.length + 1e-5); return x.map((v, i) => v * s * scale[i]) }
    turn(x, at) { // rotary positions, for each head
      const size = this.c.d / this.c.heads, half = size / 2, y = new Float32Array(x.length);
      for (let h = 0; h < this.c.heads; h++) for (let i = 0; i < half; i++) {
        const angle = at / 1e4 ** (i / half), c = Math.cos(angle), s = Math.sin(angle), a = x[h * size + i], b = x[h * size + half + i];
        y[h * size + i] = a * c - b * s; y[h * size + half + i] = a * s + b * c;
      } return y;
    }
    odds(x) { return this.mul(this.w['emb.weight'], this.norm(this.w['norm.scale'], x), this.c.vocab) }
    // Feed one token. Returns the scores for the next one, where every head looked, and the guess after every layer.
    feed(id) {
      const { d, heads, hidden, layers } = this.c, size = d / heads, at = this.t++, looks = [], lens = [];
      let x = this.w['emb.weight'].slice(id * d, id * d + d);
      for (let l = 0; l < layers; l++) {
        const p = `blocks.${l}.`, qkv = this.mul(this.w[p + 'attn.qkv.weight'], this.norm(this.w[p + 'n1.scale'], x), 3 * d);
        const q = this.turn(qkv.subarray(0, d), at), y = new Float32Array(d);
        this.keys[l].push(this.turn(qkv.subarray(d, 2 * d), at)); this.values[l].push(qkv.slice(2 * d));
        looks.push(Array.from({ length: heads }, (_, h) => {
          const look = new Float32Array(at + 1); let top = -Infinity, sum = 0;
          for (let j = 0; j <= at; j++) { const k = this.keys[l][j]; let s = 0; for (let i = h * size; i < h * size + size; i++) s += q[i] * k[i]; look[j] = s / Math.sqrt(size); top = Math.max(top, look[j]) }
          for (let j = 0; j <= at; j++) sum += look[j] = Math.exp(look[j] - top);
          for (let j = 0; j <= at; j++) { look[j] /= sum; const v = this.values[l][j]; for (let i = h * size; i < h * size + size; i++) y[i] += look[j] * v[i] }
          return look;
        }));
        const a = this.mul(this.w[p + 'attn.out.weight'], y, d); x = x.map((v, i) => v + a[i]);
        const n = this.norm(this.w[p + 'n2.scale'], x), g = this.mul(this.w[p + 'gate.weight'], n, hidden), u = this.mul(this.w[p + 'up.weight'], n, hidden);
        const f = this.mul(this.w[p + 'down.weight'], g.map((v, i) => v / (1 + Math.exp(-v)) * u[i]), d); x = x.map((v, i) => v + f[i]);
        lens.push(this.odds(x));
      }
      return { scores: lens[layers - 1], looks, lens };
    }
  }
  // Scores -> probabilities. A low temperature makes the favourite stronger, a high one evens things out.
  TinyGPT.chances = (scores, temperature = 1) => { let top = -Infinity, sum = 0; for (const s of scores) top = Math.max(top, s); const p = scores.map(s => Math.exp((s - top) / temperature)); for (const v of p) sum += v; return p.map(v => v / sum) };
  TinyGPT.best = (p, n) => Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, n);
  TinyGPT.pick = (p, n = 40, dice = Math.random) => { const top = TinyGPT.best(p, n); let r = dice() * top.reduce((s, i) => s + p[i], 0); for (const i of top) if ((r -= p[i]) <= 0) return i; return top[0] };
  root.TinyGPT = TinyGPT;
})(typeof window == 'undefined' ? globalThis : window);
