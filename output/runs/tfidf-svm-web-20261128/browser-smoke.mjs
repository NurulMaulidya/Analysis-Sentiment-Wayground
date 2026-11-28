import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'

const prefix = path.resolve('output/runs/tfidf-svm-web-20261128')
const base = 'http://127.0.0.1:54528'
const debug = 'http://127.0.0.1:54579'
const processes = []
let socket
const diagnostics = []
function start(bin, args, options = {}) {
  const child = spawn(bin, args, { windowsHide: true, ...options })
  processes.push(child)
  child.on('error', err => diagnostics.push(err.message))
  child.stderr?.on('data', chunk => diagnostics.push(chunk.toString()))
  child.stdout?.on('data', chunk => diagnostics.push(chunk.toString()))
  child.on('exit', (code, signal) => diagnostics.push(`${bin} exit ${code} ${signal || ''}\n`))
  return child
}
async function until(check, label, timeout = 25000) {
  const end = Date.now() + timeout
  do {
    try { const value = await check(); if (value) return value } catch {}
    await wait(200)
  } while (Date.now() < end)
  throw new Error(label + '\n' + diagnostics.slice(-10).join(''))
}
const pending = new Map()
const errors = []
let messageId = 0
function cdp(method, params) {
  const id = ++messageId
  socket.send(JSON.stringify({ id, method, params }))
  return new Promise((resolve, reject) => pending.set(id, { resolve, reject }))
}
async function run(js) {
  const result = await cdp('Runtime.evaluate', { expression: js, returnByValue: true, awaitPromise: true })
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.text)
  return result.result.value
}
const has = text => run('document.body.innerText.includes(' + JSON.stringify(text) + ')')
const clickText = text => run(`Array.from(document.querySelectorAll('button, a')).find(x => x.textContent.trim() === ${JSON.stringify(text)})?.click()`)
async function visit(route, expected) {
  await cdp('Page.navigate', { url: base + route })
  try {
    await until(async () => (await run('location.pathname + location.search')) === route && await has(expected),
      'halaman ' + route + ' tidak menampilkan ' + expected)
  } catch (error) {
    console.error('Browser text:', (await run('document.body.innerText')).slice(0, 1800), errors)
    throw error
  }
}
async function screenshot(name) {
  const image = await cdp('Page.captureScreenshot')
  await writeFile(path.join(prefix, name), Buffer.from(image.data, 'base64'))
}
try {
  await mkdir(path.join(prefix, 'browser-upload'), { recursive: true })
  start('python', ['-X','utf8','-B','-c',
    'from pathlib import Path; from backend import config; config.DATABASE_URI="sqlite:///:memory:"; config.UPLOAD_DIR=Path("output/runs/tfidf-svm-web-20261128/browser-upload"); from backend.app import app; app.run(host="127.0.0.1", port=54527, use_reloader=False, threaded=False)'])
  start(process.execPath, ['node_modules/vite/bin/vite.js','preview','--host','127.0.0.1','--port','54528','--strictPort'], { cwd: 'frontend', env: { ...process.env, WAYGROUND_API_TARGET: 'http://127.0.0.1:54527' } })
  await until(async () => {
    try {
      const direct = await fetch('http://127.0.0.1:54527/api/v1/health')
      const proxy = await fetch(base + '/api/v1/health')
      if (!proxy.ok || !direct.ok) diagnostics.push(`proxy=${proxy.status} direct=${direct.status}\n`)
      return proxy.ok && direct.ok
    } catch (error) { diagnostics.push(String(error.cause || error) + '\n') }
  }, 'Vite/Flask tidak siap', 12000)
  start('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
        ['--headless=new','--disable-gpu','--no-first-run','--disable-extensions','--remote-debugging-port=54579','--disable-sync','--disable-background-networking',
         '--user-data-dir=' + path.join(prefix,'browser-profile-' + process.pid + '-' + Date.now()), 'about:blank'])
  const target = await until(async () => (await (await fetch(debug + '/json/list')).json()).find(t => t.type === 'page'), 'Edge CDP tidak siap')
  socket = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve); socket.addEventListener('error', reject) })
  socket.addEventListener('message', event => {
    const msg = JSON.parse(event.data)
    if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.text)
    if (msg.id) {
      const handler = pending.get(msg.id)
      if (!handler) return
      pending.delete(msg.id)
      if (msg.error) handler.reject(new Error(msg.error.message))
      else handler.resolve(msg.result)
    }
  })
  await cdp('Page.enable'); await cdp('Runtime.enable'); await cdp('DOM.enable')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false })
  const pick = n => run("document.querySelector('nav[aria-label=\"Tahap eksperimen model\"] a[href$=\"experiment=" + n + "\"]').click()")
  const chooseFilter = value => run("(() => { const e = document.querySelector('[aria-label=\"Hasil eksperimen\"] select'); e.value = " + JSON.stringify(value) +
    "; e.dispatchEvent(new Event('change', { bubbles: true })) })()")
  await visit('/research', '87.92%')
  await clickText('TF-IDF & SVM')
  await until(() => has('120 dari 120 kandidat'), 'Kandidat TF-IDF tidak tampil')
  await screenshot('pengujian-tfidf.png')
  await clickText('Berikutnya')
  await until(() => has('Halaman 2 dari 10'), 'Paginasi TF-IDF tidak berjalan')
  await chooseFilter('1–2')
  await until(() => has('40 dari 120 kandidat'), 'Filter n-gram tidak berjalan')
  await pick(4)
  await until(() => has('96 dari 96 kandidat'), 'Kandidat SVM tidak tampil')
  await chooseFilter('rbf')
  await until(() => has('30 dari 96 kandidat'), 'Filter kernel tidak berjalan')
  await chooseFilter('linear')
  await until(() => has('6 dari 96 kandidat'), 'Kandidat kernel linear tidak tampil')
  await run("document.querySelector('[aria-label=\"Hasil eksperimen\"] tbody summary').click()")
  assert.ok(await has('Fold'))
  await pick(1)
  await until(() => has('3 dari 3 kandidat'), 'Uji porsi latih tidak tampil')
  await pick(2)
  await until(() => has('8 dari 8 kandidat'), 'Uji threshold tidak tampil')
  await run("document.querySelector('[aria-label=\"Hasil eksperimen\"] tbody summary').click()")
  assert.ok(await has('Confusion matrix'))
  await pick(5)
  await until(() => has('5 dari 5 kandidat'), 'Uji imbalance tidak tampil')
  assert.ok(await has('Random oversampling'))
  await pick(6)
  await until(() => has('2 dari 2 kandidat'), 'Uji strategi tidak tampil')
  assert.ok(await has('F1 Netral OOF'))
  await pick(7)
  await until(async () => await has('C referensi dipertahankan') && await has('13,77 pp') && await has('72,22%'), 'Keputusan diagnostik tidak tampil')
  await screenshot('diagnostik-regularisasi.png')
  await run("Array.from(document.querySelectorAll('h2')).find(x => x.textContent === 'Konfigurasi model final').scrollIntoView()")
  await until(async () => await has('85,43%') && await has('87,92%') && await has('20261127_230207_498702'), 'Metrik final tidak tampil')
  const matches = await run("[...document.querySelectorAll('p')].filter(x => x.textContent === 'Sesuai kandidat terpilih').length")
  assert.equal(matches, 5)
  await screenshot('konfigurasi-final.png')
  await visit('/research?tab=experiments', 'Ambang Netral 0')
  await clickText('Parameter SVM')
  await until(() => has('96 dari 96 kandidat'), 'Tautan dari Tujuh Eksperimen tidak membuka SVM')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await visit('/research?tab=model&experiment=3', '120 dari 120 kandidat')
  assert.ok(await run('document.documentElement.scrollWidth <= innerWidth'))
  assert.deepEqual(errors, [])
  console.log('PASS EDGE: tujuh eksperimen, filter dan paginasi, rincian fold dan kelas, diagnostik gap, konfigurasi aktif, serta layout seluler.')
} finally {
  if (socket?.readyState === WebSocket.OPEN) { socket.send(JSON.stringify({ id: ++messageId, method: 'Browser.close' })); await wait(350); if (socket.readyState === WebSocket.OPEN) socket.close() }
  for (const child of processes.reverse()) child.kill()
}
