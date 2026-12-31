import { createRouter, createWebHistory } from 'vue-router'
import AccuracyView from './views/AccuracyView.vue'
import ChangesView from './views/ChangesView.vue'
import DataView from './views/DataView.vue'
import DealView from './views/DealView.vue'
import WinChanceView from './views/WinChanceView.vue'

export default createRouter({
  history: createWebHistory(),
  scrollBehavior: (to, from, saved) => saved ?? (to.path === from.path ? undefined : { top: 0 }),
  routes: [
    { path: '/', component: ChangesView },
    { path: '/deals', component: WinChanceView },
    { path: '/accuracy', component: AccuracyView },
    { path: '/accuracy/:id', component: DealView },
    { path: '/data', component: DataView },
    // Addresses used by earlier versions.
    { path: '/deals/:id', redirect: (to) => ({ path: `/accuracy/${encodeURIComponent(String(to.params.id))}` }) },
    { path: '/risk', redirect: '/accuracy' },
    { path: '/model', redirect: '/accuracy' },
    { path: '/sandbox', redirect: '/accuracy' },
    { path: '/forecast', redirect: '/accuracy' },
  ],
})
