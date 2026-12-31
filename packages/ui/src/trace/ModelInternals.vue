<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, useTemplateRef } from 'vue'
import Choice from '../components/Choice.vue'
import ModelLogo from '../components/ModelLogo.vue'
import { number } from '../format'
import type { ListedModel } from '../requests'
import type { RequestRecord } from '../types'
import type { Artifact } from './artifacts'
import type { Asset } from './assets'
import SampleGrid, { exact, peak, shade } from './SampleGrid.vue'
import { layerScene, modelScene } from './scene'
import Stage from './Stage.vue'
import TensorCard from './TensorCard.vue'
import TokenBar from './TokenBar.vue'
import type { CapturedTrace, ModelSnapshot, TokenProbability } from './view'

const { record, model, trace, snapshot, probabilities, items, assets } = defineProps<{
  record: RequestRecord
  model?: ListedModel
  trace?: CapturedTrace
  snapshot?: ModelSnapshot
  /** Why there are no layers to show. */
  missing: string
  probabilities: TokenProbability[]
  items: Artifact[]
  assets: Map<string, Asset>
}>()
const emit = defineEmits<{
  /** A part of the exchange was chosen in the scene. */
  focus: [id: string]
}>()

// It starts open only when there are layers to look into, until the reader decides.
const choice = ref<boolean>()
const open = computed(() => choice.value ?? !!snapshot)

const frame = useTemplateRef('frame')
const panels = useTemplateRef('panels')
const width = ref(0)
const observer = new ResizeObserver(() => void (width.value = frame.value?.clientWidth ?? 0))
onMounted(() => observer.observe(frame.value!))
onBeforeUnmount(() => observer.disconnect())
const stacked = computed(() => width.value > 0 && width.value < 600)

const view = ref<'model' | 'layer'>('model')
const selected = ref(0)
const token = ref(0)
const entry = ref(0)
/** The chosen part of the layer. */
const at = reactive({ head: 0, feature: 0, expert: 0, weight: 0 })

const layer = computed(() => snapshot?.layers.find((item) => item.layer === selected.value) ?? snapshot?.layers[0])
const position = computed(() => (snapshot && layer.value ? snapshot.layers.indexOf(layer.value) : -1))
const matrix = computed(() => layer.value?.matrix)
const routed = computed(() => !!snapshot?.layers.some((item) => item.expert_ids))
const inside = computed(() => view.value === 'layer' && !!layer.value)
const encoder = computed(() => snapshot?.encoder)
const strongest = computed(() => peak(encoder.value?.layers.map(({ strengths }) => peak(strengths)) ?? []))
const probability = computed(() => probabilities[Math.min(token.value, probabilities.length - 1)])
const reported = computed(() => {
  const first = probability.value
  return first ? [first, ...first.alternatives.filter((item) => item.token !== first.token)] : []
})

// The record is read again every few seconds. Deriving the few values the scene
// needs keeps it from being rebuilt each time.
const name = computed(() => record.model ?? 'Model unavailable')
const count = (tokens: number | null) => (tokens === null ? 'nothing captured' : `${number(tokens)} tokens`)
const input = computed(() => count(record.prompt_tokens))
const output = computed(() => count(record.completion_tokens))
const scene = computed(() =>
  inside.value && layer.value
    ? layerScene({ layer: layer.value, ...at })
    : modelScene({
        items,
        assets,
        probabilities,
        snapshot,
        selected: layer.value?.layer,
        name: name.value,
        input: input.value,
        output: output.value,
        stacked: stacked.value,
      })
)
const place = computed(() => [model?.engine, trace?.execution ?? model?.locality].filter(Boolean).join(' · '))

function pick(next: number) {
  selected.value = next
  Object.assign(at, { head: 0, feature: 0, expert: 0, weight: 0 })
}
function step(by: number) {
  const next = snapshot?.layers[position.value + by]
  if (next) pick(next.layer)
}

/** A click in the scene moves the panels to the same part. */
function choose(id: string) {
  const [kind, text] = id.split(':')
  const index = Number(text)
  if (kind === 'layer') {
    if (layer.value?.layer === index) view.value = 'layer'
    else pick(index)
  } else if (kind === 'weight') at.weight = index
  else if (kind === 'expert') at.expert = index
  else if (kind === 'attention') at.head = index
  else if (kind === 'feature') at.feature = index
  else if (kind === 'whole') {
    const part = panels.value?.querySelector(`[data-part="${text}"]`)
    part?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  } else emit('focus', id)
}
</script>

<template>
  <div ref="frame">
    <details class="part" :open="open">
      <summary @click.prevent="choice = !open">
        <strong class="font-semibold">3D inspector</strong>{{ ' ' }}
        <span class="dim ms-2 text-xs">
          {{ snapshot ? `${snapshot.layers.length} of ${snapshot.layer_count} layers recorded` : missing }}
        </span>
      </summary>
      <section v-if="open" class="grid gap-3" aria-label="3D inspector">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <p class="dim text-xs">
            <ModelLogo :model="name" />{{ place || name }}
            <template v-if="model?.modalities_in?.length && model.modalities_out?.length">
              · {{ model.modalities_in.join(', ') }} → {{ model.modalities_out.join(', ') }}
            </template>
            <template v-if="snapshot"> · {{ number(snapshot.context_size) }} context</template>
          </p>
          <Choice
            v-if="snapshot"
            v-model="view"
            label="Inspector view"
            :options="[
              { value: 'model', name: 'Model' },
              { value: 'layer', name: `Layer ${layer?.layer}` },
            ]" />
        </div>

        <Stage
          :scene="scene"
          :view="inside ? 'layer' : 'model'"
          :yaw="inside ? -0.85 : -0.5"
          :label="inside ? `Inside decoder layer ${layer?.layer}` : `${name} in 3D`"
          @pick="choose" />

        <template v-if="snapshot && layer">
          <div class="flex flex-wrap items-center gap-2">
            <button
              type="button"
              class="control"
              aria-label="Previous recorded layer"
              :disabled="position <= 0"
              @click="step(-1)">
              ‹
            </button>
            <label class="flex items-center gap-2">
              Layer
              <select :value="layer.layer" @change="pick(Number(($event.target as HTMLSelectElement).value))">
                <option v-for="item in snapshot.layers" :key="item.layer" :value="item.layer">{{ item.layer }}</option>
              </select>
              <span class="dim">of {{ snapshot.layer_count }}</span>
            </label>
            <button
              type="button"
              class="control"
              aria-label="Next recorded layer"
              :disabled="position >= snapshot.layers.length - 1"
              @click="step(1)">
              ›
            </button>
            <span class="dim text-xs">
              One forward pass, at token {{ snapshot.token_id }}, position {{ snapshot.token_position }}. Dashed parts
              were not recorded.
            </span>
          </div>

          <div ref="panels" class="grid gap-3 md:grid-cols-2">
            <template v-if="!inside">
              <div v-if="encoder" class="part scroll-mt-16" data-part="encoder">
                <h3>Media encoder</h3>
                <p class="dim text-xs">
                  Signal strength in {{ encoder.layers[0]!.strengths.length }} of {{ number(encoder.patches) }} patches,
                  one row a layer. Each row is shaded against its own strongest patch, because the signal grows from
                  layer to layer.
                </p>
                <div class="grid gap-px" aria-hidden="true">
                  <div v-for="item in encoder.layers" :key="item.layer" class="flex gap-px">
                    <i
                      v-for="(strength, index) in item.strengths"
                      :key="index"
                      class="patch"
                      :title="`Layer ${item.layer}: ${exact(strength)}`"
                      :style="{ '--level': shade(strength, peak(item.strengths)) }"></i>
                  </div>
                </div>
                <p class="dim text-xs">
                  {{ encoder.layers.length }} layers, {{ number(encoder.width) }} values wide. Strongest:
                  {{ exact(strongest) }}
                </p>
              </div>
              <TensorCard
                v-if="snapshot.embedding"
                v-model="entry"
                class="scroll-mt-16"
                data-part="embedding"
                title="Embedding"
                name="Embedding"
                :sample="snapshot.embedding" />
              <div v-if="snapshot.head" class="part scroll-mt-16" data-part="head">
                <h3>Next token</h3>
                <p class="dim text-xs">
                  Likeliest of {{ number(snapshot.head.vocabulary) }}, before temperature and other sampling settings
                </p>
                <TokenBar
                  v-for="(item, index) in snapshot.head.tokens"
                  :key="item.id"
                  :text="item.text"
                  :probability="item.probability"
                  :first="index === 0" />
              </div>
            </template>

            <TensorCard v-model="at.head" title="Attention output" name="Attention" :sample="layer.attention" />
            <div v-if="routed" class="part">
              <h3>Expert routing</h3>
              <div v-if="layer.expert_ids?.length" class="experts">
                <button
                  v-for="(id, index) in layer.expert_ids"
                  :key="index"
                  type="button"
                  class="expert"
                  :aria-pressed="index === at.expert"
                  @click="at.expert = index">
                  <code>Expert {{ id }}</code>
                  <span v-if="layer.expert_weights?.[index] !== undefined" class="dim">
                    Weight {{ exact(layer.expert_weights[index]!) }}
                  </span>
                </button>
              </div>
              <p v-else class="dim text-sm">No expert routing tensor was recorded for this layer.</p>
            </div>

            <TensorCard
              v-model="at.feature"
              title="Feed-forward output"
              name="Feed-forward"
              :sample="layer.activation" />
            <div v-if="routed" class="part">
              <h3>Router weights</h3>
              <template v-if="matrix">
                <p class="dim text-xs">
                  {{ matrix.tensor }} · {{ matrix.rows }} × {{ matrix.columns }} sample of {{ matrix.shape[0] }} ×
                  {{ matrix.shape[1] }}
                </p>
                <SampleGrid
                  v-model="at.weight"
                  :values="matrix.values"
                  :columns="matrix.columns"
                  :text="(value) => value.toPrecision(2)"
                  :label="
                    (value, index) =>
                      `Row ${Math.floor(index / matrix!.columns)}, column ${index % matrix!.columns}, ${exact(value)}`
                  " />
                <p class="dim text-xs">
                  Row {{ Math.floor(at.weight / matrix.columns) }}, column {{ at.weight % matrix.columns }} ·
                  {{ exact(matrix.values[at.weight] ?? 0) }}
                </p>
              </template>
              <p v-else class="dim text-sm">Router weights are sampled only at the first, middle and last layers.</p>
            </div>
            <p v-else class="part dim text-sm">
              No layer recorded expert routing, which is normal for a model without experts.
            </p>
          </div>
        </template>
      </section>
    </details>
  </div>

  <div v-if="reported.length" class="part">
    <label class="flex flex-wrap items-center justify-between gap-2">
      <strong>Token probabilities from the response</strong>
      <select v-model="token" aria-label="Reported token">
        <option v-for="(item, index) in probabilities" :key="index" :value="index">
          {{ index + 1 }} · {{ item.token.trim() || '␣' }}
        </option>
      </select>
    </label>
    <TokenBar
      v-for="(item, index) in reported"
      :key="index"
      :text="item.token"
      :probability="item.probability"
      :first="index === 0" />
  </div>
</template>

<style scoped>
.patch {
  flex: 1;
  height: 5px;
  background: rgba(128, 181, 255, var(--level));
}
.experts {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(230px, 100%), 1fr));
  column-gap: 6.5px;
}
.expert {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 5px 9px;
  border: 1px solid transparent;
  border-radius: 8px;
  background: transparent;
  font-weight: 400;
}
.expert[aria-pressed='true'] {
  border-color: var(--accent);
  background: var(--well);
}
</style>
