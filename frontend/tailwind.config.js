/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        background: '#0a0a0a',
        surface: '#111111',
        surfaceHover: '#1a1a1a',
        borderContent: '#222222',
        textPrimary: '#ededed',
        textSecondary: '#a1a1aa',
        inputBg: '#18181b',
      },
      fontFamily: {
        sans: ['Inter', 'SF Pro Display', 'sans-serif'],
      },
      boxShadow: {
        'glow': '0 0 40px -10px rgba(255, 255, 255, 0.1)',
      }
    },
  },
  plugins: [],
}
