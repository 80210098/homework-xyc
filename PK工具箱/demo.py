"""Local-only hotel sentiment demo. No training or model downloads."""
import argparse
import csv
import io
import json
import math
import time
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_csv(text):
    reader = csv.DictReader(io.StringIO(text.lstrip('\ufeff'), newline=''), strict=True)
    if 'review' not in (reader.fieldnames or []):
        raise ValueError('CSV 必须包含 review 列，可选 id 列。')
    rows = []
    for i, row in enumerate(reader, 1):
        if i > 2000:
            raise ValueError('单次最多 2000 条，请分批导入。')
        if None in row or not (row.get('review') or '').strip():
            raise ValueError(f'第 {i} 条评论为空或列数异常。')
        rows.append({'id': row.get('id') or str(i), 'review': row['review']})
    if not rows:
        raise ValueError('没有可分析的评论。')
    return rows


def live(folder, target):
    import decision as d
    torch = d.torch
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if target == 'auto' else target)
    cfg = {'temperature':1.} if folder.name=='original' else json.loads((folder / 'metrics.json').read_text(encoding='utf8'))
    if 'reference_pool' in cfg and (folder / 'references.safetensors').stat().st_size < 1024:
        raise RuntimeError('Missing LFS data. Run git lfs pull before offline use.')
    torch.manual_seed(42)
    model, tok, _ = d.load_checkpoint(str(d.BASE))
    model.to(device)
    if folder.name!='original':d.restore(model, folder)
    d.configure_features(model, cfg.get('features', 'last'))
    if cfg.get('pool_markers'):
        d.configure_pool(model, tok)
    model.eval().requires_grad_(False)
    if 'reference_pool' in cfg:
        from reference_pool import ReferenceScorer
        predict = ReferenceScorer(model, tok, device, cfg, folder).predict
    elif 'depths' in cfg:
        from depth_head import DepthScorer
        predict = DepthScorer(model, tok, device, cfg, folder).predict
    else:
        prompts = cfg.get('prompts', [cfg.get('prompt', 'original')])
        weight = cfg.get('excerpt_weight', cfg.get('verdict_weight', 0.))
        def predict(rows):
            return d.score_reviews(model, tok, rows, device, prompts, weight, cfg.get('excerpt_kind', 'verdict'))

    @torch.no_grad()
    def infer(text):
        rows = [{'review': text}]
        start = time.perf_counter()
        scores = predict(rows)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        result = d.predicted(rows, scores, cfg['temperature'])[0]
        if not math.isfinite(result['confidence']):
            raise RuntimeError('Non-finite confidence')
        return dict(result, ms=round(elapsed, 2))
    return infer, str(device).upper()


class Handler(BaseHTTPRequestHandler):
    def send(self, body, status=200, mime='application/json'):
        data = (json.dumps(body, ensure_ascii=False) if mime == 'application/json' else body).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/':
            self.send((ROOT / 'demo.html').read_text(encoding='utf8'), mime='text/html')
        elif self.path == '/info':
            self.send(self.server.info)
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.headers.get('Host') != self.server.address or
                self.headers.get('Origin') != 'http://' + self.server.address or
                self.headers.get_content_type() != 'application/json'):
            return self.send_error(403)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 8_000_000:
                raise ValueError('请求过大，请分批处理。')
            text = json.loads(self.rfile.read(size))['text']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('请输入评论。')
            if self.path == '/csv':
                return self.send(parse_csv(text))
            if self.path != '/infer' or len(text) > 20000:
                raise ValueError('仅支持 20000 字以内的单条评论。')
            with self.server.lock:
                result = self.server.infer(text)
            self.send(result)
        except (ValueError, csv.Error, KeyError, TypeError) as exc:
            self.send({'error': str(exc)}, 400)
        except Exception as exc:
            print(type(exc).__name__, exc, flush=True)
            self.send({'error': '推理失败，请检查终端和显存。'}, 500)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='gpu_weighted')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--replay', action='store_true', help='Only replay saved probes, never infer')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    folder = ROOT / 'results' / args.run
    probes = list(csv.DictReader((ROOT / 'data/probes.csv').read_text(encoding='utf-8-sig').splitlines()))
    if args.replay:
        with (folder / 'probes.csv').open(encoding='utf-8-sig') as f:
            records = {r['id']: r for r in csv.DictReader(f)}
        lookup = {p['review']: records[p['id']] for p in probes}
        def infer(text):
            if text not in lookup:
                raise ValueError('回放模式仅支持内置例句。请启动实时模型分析自定义文本。')
            r = lookup[text]
            return dict(label=int(r['label']), confidence=float(r['confidence']), ms=None)
        device = '回放'
    else:
        print('Loading', args.run, flush=True)
        infer, device = live(folder, args.device)
        infer(probes[0]['review'])
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.address = f'127.0.0.1:{server.server_port}'
        server.info = dict(run=args.run, device=device, probes=probes, replay=args.replay)
        server.lock = threading.Lock()
        server.infer = infer
        url = 'http://' + server.address
        print(url, '  Ctrl+C to stop', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
