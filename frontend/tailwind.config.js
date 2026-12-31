/** @type {import('tailwindcss').Config} */
const token = (name) => `rgb(var(--${name}) / <alpha-value>)`

// Values live in src/style.css. Components use these names and never a raw color,
// so a second theme only has to redefine the variables.
export default {
  content: ['./index.html', './src/**/*.{vue,ts}'],
  theme: {
    colors: {
      transparent: 'transparent',
      current: 'currentColor',
      paper: token('paper'),
      mist: token('mist'),
      tint: token('tint'),
      line: token('line'),
      control: token('control'),
      ink: { DEFAULT: token('ink'), soft: token('ink-soft') },
      band: {
        DEFAULT: token('band'),
        raised: token('band-raised'),
        line: token('band-line'),
        text: token('band-text'),
        soft: token('band-soft'),
        total: token('band-total'),
      },
      // Reserved for money and dates that moved. Never decoration.
      up: { DEFAULT: token('up'), band: token('up-band') },
      down: { DEFAULT: token('down'), band: token('down-band') },
    },
    fontFamily: { sans: ['"Archivo Variable"', 'system-ui', 'sans-serif'] },
    fontSize: {
      xs: ['0.75rem', '1rem'],
      sm: ['0.8125rem', '1.125rem'],
      base: ['0.9375rem', '1.375rem'],
      lg: ['1.125rem', '1.5rem'],
      xl: ['1.5rem', '1.875rem'],
      display: ['clamp(1.75rem, 1.2rem + 2vw, 2.625rem)', '1.08'],
    },
    // Two radii: one for things you press, one for the sheet they sit on.
    borderRadius: { none: '0', control: '5px', sheet: '10px', full: '9999px' },
    extend: { maxWidth: { page: '88rem' } },
  },
  plugins: [],
}
