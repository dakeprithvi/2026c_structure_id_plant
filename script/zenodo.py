#!/usr/bin/env python3
"""
zenodo.py -- git-like sync of a project's dataset files with a Zenodo record.

The local folder (default backups/*.pickle) is the source of truth; Zenodo is
the remote. Every `push` cuts a new *version* of the same record (same concept
DOI, new version DOI), uploading only files whose md5 changed, deleting files
that no longer exist locally, and publishing -- no web interface needed.

Commands (git analogues)
    status            what differs between local files and the latest version
    log               list the published versions (version, date, DOI)
    push [-v V] [-m MSG] [--dry-run] [--keep-draft] [--yes]
                      new version: sync files, bump version, publish
    pull [-v V] [--force]
                      download a version's files into the local folder
    init [--yes]      create a brand-new record from zenodo.json "metadata"
    discard [--yes]   drop an unpublished draft left by an interrupted push

Config: zenodo.json next to the Makefile (committed; holds no secrets)
    {
      "record":  21464341,              # any version id of the record; omit before init
      "sandbox": false,                 # true -> sandbox.zenodo.org (for testing)
      "files":   "backups/*.pickle",    # glob of files to publish
      "metadata": {}                    # optional overrides applied on every push;
    }                                   # required (title, ...) for init, see below

Token (never in the repo): $ZENODO_TOKEN or ~/.zenodo_token
(sandbox: $ZENODO_SANDBOX_TOKEN or ~/.zenodo_sandbox_token), scopes
deposit:write + deposit:actions.

New record from scratch: put the metadata in zenodo.json, without "record":
    "metadata": {
      "title": "Dataset for '...'", "upload_type": "dataset",
      "description": "...", "license": "cc-by-4.0", "version": "v1.0",
      "creators": [{"name": "Last, First", "affiliation": "UCSB"}],
      "keywords": ["..."]
    }
then `zenodo.py init`. The DOI is reserved first and printed, the record id is
written back into zenodo.json, and every later release is just `push`.

An interrupted push/init leaves a draft on Zenodo; rerunning the same command
resumes it (already-uploaded files are not sent again).
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import sys
import time
from urllib.parse import quote

import requests

HOSTS = {False: 'https://zenodo.org', True: 'https://sandbox.zenodo.org'}
TOKEN_ENV = {False: 'ZENODO_TOKEN', True: 'ZENODO_SANDBOX_TOKEN'}
TOKEN_FILE = {False: '~/.zenodo_token', True: '~/.zenodo_sandbox_token'}
DEFAULT_FILES = 'backups/*.pickle'

# metadata keys the deposit API accepts on update; anything else read back from
# Zenodo (doi, prereserve_doi, relations, ...) is dropped before a PUT
WRITABLE = {
    'upload_type', 'publication_type', 'image_type', 'title', 'creators',
    'description', 'access_right', 'license', 'embargo_date',
    'access_conditions', 'keywords', 'notes', 'related_identifiers',
    'contributors', 'references', 'communities', 'grants', 'subjects',
    'version', 'language', 'locations', 'dates', 'method',
    'journal_title', 'journal_volume', 'journal_issue', 'journal_pages',
    'conference_title', 'conference_acronym', 'conference_dates',
    'conference_place', 'conference_url', 'conference_session',
    'conference_session_part', 'imprint_publisher', 'imprint_isbn',
    'imprint_place', 'partof_title', 'partof_pages', 'thesis_supervisors',
    'thesis_university',
}
# version links Zenodo maintains itself; sending them back is rejected
AUTO_RELATIONS = {'isVersionOf', 'hasVersion', 'isNewVersionOf',
                  'isPreviousVersionOf'}


# ── small helpers ────────────────────────────────────────────────────────────
def die(msg):
    print(f'zenodo: error: {msg}', file=sys.stderr)
    sys.exit(1)


def human(n):
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def confirm(prompt, assume_yes):
    if assume_yes:
        return
    if not sys.stdin.isatty():
        die('confirmation needed but stdin is not a terminal; pass --yes')
    if input(f'{prompt} [y/N] ').strip().lower() not in ('y', 'yes'):
        print('Aborted.')
        sys.exit(0)


def bump(version):
    """v1.0 -> v1.1, 2.3.4 -> 2.3.5: increment the last number; None when the
    latest version carries no usable version string (then -v is required)."""
    m = re.match(r'^(.*?)(\d+)(\D*)$', version or '')
    if not m:
        return None
    return f'{m.group(1)}{int(m.group(2)) + 1}{m.group(3)}'


def next_from_count(z, record):
    """Fallback when the latest version has no version string: with n published
    versions the next one is v1.n (one unlabelled v1.0 -> v1.1)."""
    return f'v1.{len(z.versions(record))}'


def today():
    return datetime.date.today().isoformat()


# ── config ───────────────────────────────────────────────────────────────────
def load_config(path):
    if not os.path.exists(path):
        die(f'{path} not found (see the docstring of {sys.argv[0]})')
    with open(path) as fh:
        return json.load(fh)


def save_config(path, cfg):
    with open(path, 'w') as fh:
        json.dump(cfg, fh, indent=2)
        fh.write('\n')


def local_files(cfg):
    paths = sorted(glob.glob(cfg.get('files', DEFAULT_FILES)))
    files = {}
    for p in paths:
        if os.path.isfile(p):
            name = os.path.basename(p)
            if name in files:
                die(f'two local files share the name {name}')
            files[name] = p
    return files


# ── API client ───────────────────────────────────────────────────────────────
class Zenodo:
    def __init__(self, sandbox):
        self.host = HOSTS[sandbox]
        self.api = self.host + '/api'
        token = os.environ.get(TOKEN_ENV[sandbox])
        tfile = os.path.expanduser(TOKEN_FILE[sandbox])
        if not token and os.path.exists(tfile):
            with open(tfile) as fh:
                token = fh.read().strip()
        if not token:
            die(f'no token: set ${TOKEN_ENV[sandbox]} or write it to {TOKEN_FILE[sandbox]}')
        self.s = requests.Session()
        self.s.headers['Authorization'] = f'Bearer {token}'

    def req(self, method, url, ok=(200, 201, 202, 204), **kw):
        """JSON request with retries on rate limits / server / network errors."""
        if not url.startswith('http'):
            url = self.api + url
        kw.setdefault('timeout', 120)
        for attempt in range(5):
            try:
                r = self.s.request(method, url, **kw)
            except requests.RequestException as e:
                err = str(e)
            else:
                if r.status_code in ok:
                    return r
                if r.status_code not in (429, 500, 502, 503, 504):
                    die(f'{method} {url} -> {r.status_code}: {r.text[:600]}')
                err = f'{r.status_code}'
            wait = 2 ** attempt * 3
            print(f'  ({method} failed: {err}; retrying in {wait}s)')
            time.sleep(wait)
        die(f'{method} {url} kept failing')

    def get(self, url, **kw):
        return self.req('GET', url, **kw).json()

    # records / depositions ---------------------------------------------------
    def deposition(self, dep_id):
        return self.get(f'/deposit/depositions/{dep_id}')

    def latest_id(self, record):
        """Id of the latest *published* version of the record `record` belongs to."""
        r = self.req('GET', f'/records/{record}/versions/latest', ok=(200, 404))
        if r.status_code == 200:
            return str(r.json()['id'])
        rec = self.get(f'/records/{record}')
        latest = rec.get('links', {}).get('latest')
        return str(self.get(latest)['id']) if latest else str(rec['id'])

    def open_draft(self, published):
        """The unpublished new-version draft hanging off `published`, or None."""
        url = published.get('links', {}).get('latest_draft')
        if not url:
            return None
        d = self.get(url)
        if d.get('submitted') or str(d['id']) == str(published['id']):
            return None
        return d

    def new_version(self, published):
        """Open (or reuse) the new-version draft of a published deposition."""
        draft = self.open_draft(published)
        if draft:
            print(f'Resuming open draft {draft["id"]}.')
            return draft
        j = self.req('POST', f'/deposit/depositions/{published["id"]}/actions/newversion').json()
        url = j.get('links', {}).get('latest_draft')
        draft = self.get(url) if url else j
        if draft.get('submitted') or str(draft['id']) == str(published['id']):
            die('Zenodo did not return a new draft')
        print(f'Opened new-version draft {draft["id"]}.')
        if not draft.get('files') and published.get('files'):
            # carry the previous version's files over so unchanged ones are
            # not re-uploaded; harmless if Zenodo already copied them
            self.req('POST', f'{self.api}/records/{draft["id"]}/draft/actions/files-import',
                     ok=(200, 201, 202, 204, 400, 404, 405))
            draft = self.deposition(draft['id'])
        return draft

    def versions(self, record):
        # the versions listing wants a concrete version id, not the concept id
        j = self.get(f'/records/{self.latest_id(record)}/versions',
                     params={'size': 100, 'sort': 'version', 'allversions': 'true'})
        hits = j.get('hits', {}).get('hits', []) if isinstance(j, dict) else j
        return sorted(hits, key=lambda h: (h.get('metadata', {}).get('publication_date', ''),
                                           int(h['id'])))

    # files --------------------------------------------------------------------
    @staticmethod
    def remote_files(dep):
        out = {}
        for f in dep.get('files', []) or []:
            name = f.get('filename') or f.get('key')
            out[name] = {'id': f.get('id'), 'md5': (f.get('checksum') or '').replace('md5:', ''),
                         'size': f.get('filesize') or f.get('size') or 0,
                         'download': f.get('links', {}).get('download')
                                     or f.get('links', {}).get('self')}
        return out

    def delete_file(self, dep, name, info):
        if info.get('id'):
            self.req('DELETE', f'/deposit/depositions/{dep["id"]}/files/{info["id"]}')
        else:
            self.req('DELETE', f'{dep["links"]["bucket"]}/{quote(name)}')

    def upload(self, dep, name, path):
        url = f'{dep["links"]["bucket"]}/{quote(name)}'
        for attempt in range(4):
            t0 = time.time()
            try:
                with open(path, 'rb') as fh:
                    r = self.s.put(url, data=fh, timeout=(30, None))
            except requests.RequestException as e:
                err = str(e)
            else:
                if r.status_code in (200, 201):
                    return time.time() - t0
                err = f'{r.status_code}: {r.text[:300]}'
            wait = 2 ** attempt * 5
            print(f'    upload failed ({err}); retrying in {wait}s')
            time.sleep(wait)
        die(f'could not upload {name}')

    def download(self, url, path):
        tmp = path + '.part'
        with self.s.get(url, stream=True, timeout=(30, None)) as r:
            if r.status_code != 200:
                die(f'download {url} -> {r.status_code}')
            with open(tmp, 'wb') as fh:
                for chunk in r.iter_content(8 << 20):
                    fh.write(chunk)
        os.replace(tmp, path)


# ── diffing ──────────────────────────────────────────────────────────────────
def diff(local, remote):
    """{'new': [...], 'modified': [...], 'deleted': [...], 'unchanged': [...]}"""
    out = {'new': [], 'modified': [], 'deleted': [], 'unchanged': []}
    for name, path in local.items():
        if name not in remote:
            out['new'].append(name)
        elif md5(path) != remote[name]['md5']:
            out['modified'].append(name)
        else:
            out['unchanged'].append(name)
    out['deleted'] = sorted(set(remote) - set(local))
    return out


def print_diff(d, local, remote):
    for kind in ('new', 'modified', 'deleted'):
        for name in d[kind]:
            size = os.path.getsize(local[name]) if name in local else remote[name]['size']
            print(f'  {kind + ":":<10} {name}  ({human(size)})')
    print(f'  {len(d["unchanged"])} unchanged')
    up = sum(os.path.getsize(local[n]) for n in d['new'] + d['modified'])
    return up


def concept_doi(rec):
    """Concept DOI of a record/deposition JSON (falls back to the concept recid)."""
    doi = rec.get('conceptdoi')
    if not doi and rec.get('conceptrecid'):
        doi = f'10.5281/zenodo.{rec["conceptrecid"]}'
    return doi or '?'


def clean_metadata(md):
    md = {k: v for k, v in md.items() if k in WRITABLE}
    if isinstance(md.get('license'), dict):
        md['license'] = md['license'].get('id')
    if 'related_identifiers' in md:
        md['related_identifiers'] = [r for r in md['related_identifiers']
                                     if r.get('relation') not in AUTO_RELATIONS]
    return md


def sync_files(z, dep, local):
    """Make the draft's files exactly the local set (upload changed/new, delete
    stale), then verify every md5 against the local copy."""
    remote = z.remote_files(dep)
    d = diff(local, remote)
    for name in d['modified'] + d['deleted']:
        print(f'  delete  {name}')
        z.delete_file(dep, name, remote[name])
    todo = d['new'] + d['modified']
    for i, name in enumerate(todo, 1):
        size = os.path.getsize(local[name])
        print(f'  upload  [{i}/{len(todo)}] {name}  ({human(size)}) ...', end='', flush=True)
        dt = z.upload(dep, name, local[name])
        print(f' {dt:.0f}s')
    dep = z.deposition(dep['id'])
    check = diff(local, z.remote_files(dep))
    if check['new'] or check['modified'] or check['deleted']:
        die(f'post-upload check failed: {check}; rerun the same command to resume')
    print(f'  verified {len(check["unchanged"])} files (md5)')
    return dep


def publish(z, dep):
    j = z.req('POST', f'/deposit/depositions/{dep["id"]}/actions/publish').json()
    doi = j.get('doi') or j.get('metadata', {}).get('doi')
    concept = j.get('conceptdoi')
    url = j.get('links', {}).get('html') or j.get('links', {}).get('record_html')
    print(f'\nPublished {j.get("metadata", {}).get("version", "")}')
    print(f'  version DOI : {doi}')
    if concept:
        print(f'  concept DOI : {concept}   (always resolves to the latest version)')
    print(f'  record      : {url or z.host + "/records/" + str(j["id"])}')
    return j


# ── commands ─────────────────────────────────────────────────────────────────
def cmd_status(z, cfg, args):
    if not cfg.get('record'):
        die('no "record" in zenodo.json yet; run init')
    pub = z.deposition(z.latest_id(cfg['record']))
    md = pub.get('metadata', {})
    print(f'Concept DOI {concept_doi(pub)}   (cite this; always resolves to the latest version)')
    print(f'Latest version {md.get("version", "?")} ({md.get("publication_date", "?")}), '
          f'record {pub["id"]}, version DOI {pub.get("doi") or md.get("doi")}')
    local, remote = local_files(cfg), z.remote_files(pub)
    d = diff(local, remote)
    if not (d['new'] or d['modified'] or d['deleted']):
        print(f'Up to date: {len(d["unchanged"])} files match {cfg.get("files", DEFAULT_FILES)}.')
    else:
        print(f'Changes in {cfg.get("files", DEFAULT_FILES)} not yet on Zenodo:')
        up = print_diff(d, local, remote)
        nxt = bump(md.get('version')) or next_from_count(z, cfg['record'])
        print(f'push would upload {human(up)} as version {nxt}')
    draft = z.open_draft(pub)
    if draft:
        print(f'Note: unpublished draft {draft["id"]} exists; push resumes it, discard drops it.')


def cmd_log(z, cfg, args):
    if not cfg.get('record'):
        die('no "record" in zenodo.json yet; run init')
    hits = z.versions(cfg['record'])
    if hits:
        print(f'Concept DOI {concept_doi(hits[-1])}   (cite this; always resolves to the latest version)')
        print('Version DOIs (each pins one snapshot):')
    for h in hits:
        md = h.get('metadata', {})
        doi = h.get('doi') or md.get('doi') or ''
        nf = len(h.get('files', []) or [])
        print(f'{md.get("version", "?"):<10} {md.get("publication_date", "?"):<12} '
              f'{doi:<28} record {h["id"]}  ({nf} files)')


def cmd_push(z, cfg, args):
    if not cfg.get('record'):
        die('no "record" in zenodo.json yet; run init')
    pub = z.deposition(z.latest_id(cfg['record']))
    local = local_files(cfg)
    if not local:
        die(f'no files match {cfg.get("files", DEFAULT_FILES)}')
    remote = z.remote_files(pub)
    d = diff(local, remote)
    changed = d['new'] or d['modified'] or d['deleted']
    draft = z.open_draft(pub)
    if not changed and not args.force and not draft:
        print('Everything up to date; nothing to push (use --force for a metadata-only version).')
        return
    old = pub.get('metadata', {}).get('version')
    version = args.version or bump(old) or next_from_count(z, cfg['record'])
    print(f'Push {old} -> {version} (record {pub["id"]}):')
    up = print_diff(d, local, remote)
    print(f'  upload size: {human(up)}')
    if args.message:
        print(f'  message: {args.message}')
    if args.dry_run:
        print('(dry run: nothing sent)')
        return
    confirm('Create the new version' + ('' if args.keep_draft else ' and PUBLISH it') + '?',
            args.yes)

    dep = z.new_version(pub)
    dep = sync_files(z, dep, local)

    md = clean_metadata(dep.get('metadata', {}))
    md.update(cfg.get('metadata', {}))
    md['version'] = version
    md['publication_date'] = today()
    if args.message:
        entry = f'{version} ({today()}): {args.message}'
        md['notes'] = f'{md["notes"]}<br>{entry}' if md.get('notes') else entry
    z.req('PUT', f'/deposit/depositions/{dep["id"]}', json={'metadata': md})

    if args.keep_draft:
        print(f'Draft {dep["id"]} ready but NOT published; run push again to publish it.')
        return
    publish(z, dep)


def cmd_pull(z, cfg, args):
    if not cfg.get('record'):
        die('no "record" in zenodo.json yet; run init')
    rec_id = z.latest_id(cfg['record'])
    if args.version:
        hits = [h for h in z.versions(cfg['record'])
                if h.get('metadata', {}).get('version') == args.version]
        if not hits:
            die(f'no version {args.version!r}; see `log`')
        rec_id = str(hits[-1]['id'])
    dep = z.deposition(rec_id)
    dest = os.path.dirname(cfg.get('files', DEFAULT_FILES)) or '.'
    os.makedirs(dest, exist_ok=True)
    print(f'Pull {dep.get("metadata", {}).get("version", "?")} (record {rec_id}) into {dest}/')
    for name, info in sorted(z.remote_files(dep).items()):
        path = os.path.join(dest, name)
        if os.path.exists(path):
            if md5(path) == info['md5']:
                continue
            if not args.force:
                print(f'  skip    {name}  (differs locally; --force overwrites)')
                continue
        print(f'  get     {name}  ({human(info["size"])})', flush=True)
        z.download(info['download'], path)
        if md5(path) != info['md5']:
            die(f'md5 mismatch after downloading {name}')
    print('Done.')


def cmd_init(z, cfg, args, cfg_path):
    local = local_files(cfg)
    if not local:
        die(f'no files match {cfg.get("files", DEFAULT_FILES)}')
    if cfg.get('record'):
        dep = z.deposition(cfg['record'])
        if dep.get('submitted'):
            die(f'record {cfg["record"]} already published; use push for new versions')
        print(f'Resuming unpublished record {dep["id"]}.')
    else:
        md = dict(cfg.get('metadata', {}))
        missing = [k for k in ('title', 'upload_type', 'description', 'creators') if not md.get(k)]
        if missing:
            die(f'zenodo.json "metadata" needs: {", ".join(missing)}')
        md.setdefault('version', 'v1.0')
        md['publication_date'] = today()
        md['prereserve_doi'] = True
        print(f'Create new record "{md["title"]}" ({md["version"]}) with {len(local)} files '
              f'({human(sum(os.path.getsize(p) for p in local.values()))}).')
        confirm('Create the record (draft, DOI reserved)?', args.yes)
        dep = z.req('POST', '/deposit/depositions', json={'metadata': md}).json()
        cfg['record'] = dep['id']
        save_config(cfg_path, cfg)        # saved now so an interrupted init resumes
        doi = dep.get('metadata', {}).get('prereserve_doi', {}).get('doi')
        print(f'Draft record {dep["id"]} created; reserved DOI {doi} (written to {cfg_path}).')
    dep = sync_files(z, dep, local)
    confirm('PUBLISH the record now?', args.yes)
    j = publish(z, dep)
    if j.get('conceptdoi'):
        cfg['concept_doi'] = j['conceptdoi']
        save_config(cfg_path, cfg)


def cmd_discard(z, cfg, args):
    if not cfg.get('record'):
        die('no "record" in zenodo.json')
    draft = z.open_draft(z.deposition(z.latest_id(cfg['record'])))
    if not draft:
        print('No open draft.')
        return
    confirm(f'Delete unpublished draft {draft["id"]}?', args.yes)
    z.req('DELETE', f'/deposit/depositions/{draft["id"]}')
    print('Draft discarded.')


def main():
    ap = argparse.ArgumentParser(description='git-like sync of dataset files with Zenodo',
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('Config:')[0])
    ap.add_argument('--config', default='zenodo.json')
    ap.add_argument('--sandbox', action='store_true', help='use sandbox.zenodo.org')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('status')
    sub.add_parser('log')
    p = sub.add_parser('push')
    p.add_argument('-v', '--version', help='new version string (default: bump last number)')
    p.add_argument('-m', '--message', help='changelog line, appended to the record notes')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--keep-draft', action='store_true', help='sync but do not publish')
    p.add_argument('--force', action='store_true', help='new version even if no file changed')
    p.add_argument('-y', '--yes', action='store_true')
    p = sub.add_parser('pull')
    p.add_argument('-v', '--version')
    p.add_argument('--force', action='store_true', help='overwrite locally differing files')
    p = sub.add_parser('init')
    p.add_argument('-y', '--yes', action='store_true')
    p = sub.add_parser('discard')
    p.add_argument('-y', '--yes', action='store_true')
    args = ap.parse_args()

    cfg = load_config(args.config)
    z = Zenodo(args.sandbox or bool(cfg.get('sandbox')))
    if args.cmd == 'init':
        cmd_init(z, cfg, args, args.config)
    else:
        {'status': cmd_status, 'log': cmd_log, 'push': cmd_push,
         'pull': cmd_pull, 'discard': cmd_discard}[args.cmd](z, cfg, args)


if __name__ == '__main__':
    main()
