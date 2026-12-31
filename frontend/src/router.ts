import { createRouter, createWebHistory } from 'vue-router'
import ChangesView from './views/ChangesView.vue'
import DealView from './views/DealView.vue'
import ModelView from './views/ModelView.vue'
import WinChanceView from './views/WinChanceView.vue'

export default createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', component: ChangesView },
    { path: '/deals', component: WinChanceView },
    { path: '/deals/:id', component: DealView },
    { path: '/model', component: ModelView },
    // Addresses used before the trained model replaced the simulated scores.
    { path: '/risk', redirect: '/deals' },
    { path: '/sandbox', redirect: '/model' },
    { path: '/forecast', redirect: '/model' },
  ],
})
