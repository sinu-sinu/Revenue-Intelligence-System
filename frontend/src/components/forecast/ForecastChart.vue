<script setup lang="ts">
import { computed } from 'vue'
import { Line } from 'vue-chartjs'
import {
  CategoryScale, Chart as ChartJS, Filler, LinearScale, LineElement, PointElement, Tooltip, type ChartOptions,
} from 'chart.js'
import type { ForecastPeriod } from '@/api/types'
import { money } from '@/format'

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Filler)

const props = defineProps<{ periods: ForecastPeriod[] }>()

const token = (name: string, alpha = 1) =>
  `rgb(${getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim()} / ${alpha})`
const ink = token('ink')
const band = token('ink', 0.14)

const chartData = computed(() => {
  const range = { borderWidth: 0, pointRadius: 0, pointHoverRadius: 0, backgroundColor: band }
  return {
    labels: props.periods.map((p) => p.period.replace(/^\d{4}-W0?/, 'Wk ')),
    datasets: [
      { label: 'High (P90)', data: props.periods.map((p) => p.p90), ...range, fill: '+2' },
      {
        label: 'Median',
        data: props.periods.map((p) => p.p50),
        borderColor: ink,
        backgroundColor: ink,
        borderWidth: 2,
        pointRadius: 0,
        pointHoverRadius: 5,
        fill: false,
      },
      { label: 'Low (P10)', data: props.periods.map((p) => p.p10), ...range, fill: false },
    ],
  }
})

const font = { family: '"Archivo Variable", system-ui, sans-serif', size: 12 }
const options: ChartOptions<'line'> = {
  responsive: true,
  maintainAspectRatio: false,
  animation: false,
  interaction: { intersect: false, mode: 'index' },
  plugins: {
    legend: { display: false },
    tooltip: {
      backgroundColor: token('band'),
      displayColors: false,
      padding: 10,
      cornerRadius: 5,
      titleFont: font,
      bodyFont: font,
      callbacks: { label: (item) => `${item.dataset.label}: ${money(Math.round(item.raw as number), 'USD')}` },
    },
  },
  scales: {
    x: { grid: { display: false }, border: { color: token('control') }, ticks: { color: token('ink-soft'), font, maxRotation: 0, autoSkipPadding: 16 } },
    y: {
      beginAtZero: true,
      border: { display: false },
      grid: { color: token('line') },
      ticks: { color: token('ink-soft'), font, maxTicksLimit: 6, callback: (v) => (v ? `$${(Number(v) / 1e6).toFixed(1)}M` : '$0') },
    },
  },
}
</script>

<template>
  <div>
    <ul class="mb-3 flex gap-5 text-sm text-ink-soft">
      <li class="flex items-center gap-2"><span class="h-0.5 w-5 bg-ink" aria-hidden="true" />Median</li>
      <li class="flex items-center gap-2"><span class="h-3 w-5 rounded-[2px] bg-ink/15" aria-hidden="true" />Middle 80% of runs</li>
    </ul>
    <div class="h-80"><Line :data="chartData" :options="options" aria-label="Cumulative simulated sales by week" /></div>
  </div>
</template>
