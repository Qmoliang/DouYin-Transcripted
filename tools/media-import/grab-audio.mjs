// 一步到位：驱动 Chrome 抓媒体地址 → 立刻在 Node 里下载音轨 → 落盘后立刻校验
const port = process.argv[2] || '9334'
const id = process.argv[3]
const outPath = process.argv[4]
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()
const page = list.find((t) => t.type === 'page') || list[0]
const ws = new WebSocket(page.webSocketDebuggerUrl)
const pending = new Map()
let seq = 0
const send = (method, params = {}) => new Promise((res, rej) => {
  const mid = ++seq
  pending.set(mid, { res, rej })
  ws.send(JSON.stringify({ id: mid, method, params }))
})
const urls = new Set()
ws.addEventListener('message', (ev) => {
  const msg = JSON.parse(ev.data)
  if (msg.method === 'Network.requestWillBeSent') {
    const u = msg.params?.request?.url || ''
    if (/media-audio|media-video|\.mp4\?|\.m3u8/.test(u)) urls.add(u)
  }
  const p = pending.get(msg.id)
  if (!p) return
  pending.delete(msg.id)
  msg.error ? p.rej(new Error(JSON.stringify(msg.error))) : p.res(msg.result)
})
await new Promise((res, rej) => {
  ws.addEventListener('open', res, { once: true })
  ws.addEventListener('error', () => rej(new Error('ws fail')), { once: true })
})

await send('Network.enable')
await send('Page.enable')
await send('Page.navigate', { url: `https://www.douyin.com/video/${id}` })
await sleep(16000)

// 排序：优先纯音频轨（转写只要它）
const all = [...urls]
const audio = all.find((u) => /media-audio/.test(u)) || all.find((u) => /\.m4a/.test(u))
const pick = audio || all[0]
if (!pick) { console.log('NO_MEDIA_URL'); ws.close(); process.exit(2) }
console.log('track:', audio ? 'audio' : 'video', 'urlLen:', pick.length)

const res = await fetch(pick, {
  headers: {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36',
    Referer: 'https://www.douyin.com/',
  },
})
console.log('http:', res.status, res.headers.get('content-type'), res.headers.get('content-length'))
const buf = Buffer.from(await res.arrayBuffer())
const { writeFileSync, readFileSync } = await import('node:fs')
writeFileSync(outPath, buf)
const back = readFileSync(outPath)
const head = back.subarray(0, 16).toString('latin1').replace(/[^\x20-\x7e]/g, '.')
console.log(`downloaded=${buf.length} onDisk=${back.length} sameSize=${buf.length === back.length}`)
console.log('head:', head, 'hex:', back.subarray(0, 8).toString('hex'))
ws.close()
