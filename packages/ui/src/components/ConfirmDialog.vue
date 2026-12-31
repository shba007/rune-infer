<script setup lang="ts">
import { nextTick, ref, shallowRef, useTemplateRef, watch } from 'vue'
import { type Question, useDashboard } from '../dashboard'

const rune = useDashboard()
const dialog = useTemplateRef('dialog')
const cancel = useTemplateRef('cancel')
const confirm = useTemplateRef('confirm')
/** Stays while the dialog closes, so its text does not vanish first. */
const shown = shallowRef<Question>()
const open = ref(false)

watch(
  () => rune.question,
  async (question) => {
    open.value = !!question
    if (!question) return dialog.value?.close()
    shown.value = question
    dialog.value?.showModal()
    await nextTick()
    // Enter must not destroy anything by habit.
    ;(question.danger ? cancel : confirm).value?.focus()
  }
)
/** Also runs when the browser closes the dialog itself, on Escape. */
function closed() {
  if (open.value) void rune.answer(false)
}
</script>

<template>
  <dialog ref="dialog" class="modal" aria-labelledby="confirm-title" aria-describedby="confirm-body" @close="closed">
    <h2 id="confirm-title">{{ shown?.title }}</h2>
    <p id="confirm-body" class="dim whitespace-pre-line">{{ shown?.body }}</p>
    <div class="mt-1 flex justify-end gap-2">
      <button ref="cancel" type="button" @click="rune.answer(false)">Cancel</button>
      <button ref="confirm" type="button" :class="shown?.danger ? 'danger' : 'primary'" @click="rune.answer(true)">
        {{ shown?.action }}
      </button>
    </div>
  </dialog>
</template>
