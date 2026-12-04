<script setup>
import { computed, onMounted, ref } from 'vue'
const base = import.meta.env.VITE_API_BASE || 'http://localhost:8000'
const org = ref('atlas'), tickets = ref([]), docs = ref([]), current = ref(null)
const edit = ref(''), draft = ref(null), mode = ref('offline'), fault = ref(false)
const busy = ref(false), message = ref(''), enabled = ref(false), live = ref(false)
const state = { open: '待审核', replied: '已回写', manual: '已转人工' }
const dirty = computed(() => current.value && edit.value !== current.value.edit)
let pendingReview = null
async function api(path, body) {
  const headers = { Authorization: 'Bearer demo-' + org.value }
  const options = { headers }
  if (body) {
    headers['Content-Type'] = 'application/json'
    options.method = 'POST'
    options.body = JSON.stringify(body)
  }
  const response = await fetch(base + path, options)
  if (!response.ok) throw Error((await response.json()).detail || '请求失败')
  return response.json()
}
async function run(work) {
  busy.value = true
  message.value = ''
  try { await work() } catch (error) { message.value = String(error.message) }
  finally { busy.value = false }
}
async function open(id) {
  const next = await api('/tickets/' + id)
  current.value = next
  edit.value = next.edit
  draft.value = null
  pendingReview = null
}
function mayLeave() {
  return !dirty.value || window.confirm('当前编辑尚未保存。放弃编辑并切换？')
}
async function load(tenant) {
  org.value = tenant
  current.value = null
  tickets.value = []
  docs.value = []
  draft.value = null
  const [list, library] = await Promise.all([api('/tickets'), api('/documents')])
  tickets.value = list.tickets
  docs.value = library
  enabled.value = list.enabled
  live.value = list.live
  if (tickets.value.length) await open(tickets.value[0].id)
}
function switchOrg(event) {
  const next = event.target.value
  event.target.value = org.value
  if (mayLeave()) run(() => load(next))
}
async function generate() {
  draft.value = null
  draft.value = await api('/tickets/' + current.value.id + '/draft', { mode: mode.value, timeout_demo: fault.value })
}
async function review(action) {
  const id = current.value.id
  const body = { action, text: edit.value, revision: current.value.revision }
  const signature = JSON.stringify(body)
  if (pendingReview?.signature !== signature) pendingReview = { signature, key: crypto.randomUUID() }
  const updated = await api('/tickets/' + id + '/review', { ...body, request_id: pendingReview.key })
  tickets.value = tickets.value.map(t => t.id === id ? updated : t)
  await open(id)
  message.value = {save:'编辑已保存', confirm:'已回写模拟工单', handoff:'已转入人工队列'}[action]
}
onMounted(() => run(() => load(org.value)))
</script>

<template>
<header><strong>栖桥客服 <span>/ 工单审核台</span></strong>
<label>实验身份 <select :value="org" :disabled="busy" @change="switchOrg"><option value="atlas">Atlas 客服</option><option value="birch">Birch 客服</option></select></label></header>
<p v-if="message" role="status" class="notice">{{ message }} <button :disabled="busy" @click="mayLeave() && run(() => load(org))">刷新队列</button></p>
<div class="layout"><aside><h2>工单队列</h2>
<button v-for="t in tickets" :key="t.id" class="ticket" :aria-current="current?.id === t.id" :disabled="busy" @click="mayLeave() && run(() => open(t.id))"><small>{{ t.id }} · {{ state[t.status] }}</small>{{ t.question }}</button></aside>
<main v-if="current"><small>{{ current.id }} · {{ state[current.status] }}</small><h1>{{ current.question }}</h1>
<fieldset :disabled="busy || current.status !== 'open'">
<section v-if="enabled"><h2>回复建议</h2><div class="controls"><select v-model="mode" aria-label="建议来源" @change="draft = null">
<option value="template">标准模板</option><option value="offline">离线模拟</option><option v-if="live" value="live">真实模型</option></select>
<label v-if="mode !== 'template'"><input v-model="fault" type="checkbox">模拟超时</label>
<button @click="run(generate)">生成建议</button></div>
<div v-if="draft" class="suggestion"><p>{{ draft.reason || draft.text }}</p><details v-for="id in draft.citations" :key="id"><summary>查看原文 · {{ id }}</summary><p>{{ docs.find(d => d.id === id)?.body }}</p></details>
<small>请求 {{ draft.trace }} · {{ draft.ms }} ms</small>
<button v-if="draft.text" @click="edit = draft.text">采用到编辑区</button></div></section>
<p v-else>助手已关闭，可继续人工处理。</p>
<section><h2><label for="reply">客服回复</label></h2><textarea id="reply" v-model="edit" rows="4" placeholder="核对资料后撰写或编辑回复"></textarea>
<div class="controls"><button class="primary" :disabled="!edit.trim() || current.kind !== 'usage'" @click="run(() => review('confirm'))">确认并回写</button>
<button @click="run(() => review('save'))">保存编辑</button><button @click="run(() => review('handoff'))">转人工处理</button></div></section></fieldset>
<details><summary>本租户知识文档（含历史版本）</summary><p v-for="d in docs" :key="d.id"><b>{{ d.id }} · {{ d.current ? '现行' : '已停用' }}</b><br>{{ d.body }}</p></details>
<details><summary>审核记录 · {{ current.history.length }}</summary><p v-for="h in current.history" :key="h.revision">#{{ h.revision }} · {{ {save:'保存',confirm:'回写',handoff:'转人工'}[h.action] }} · {{ h.body || '（无附言）' }}</p></details>
</main></div></template>
