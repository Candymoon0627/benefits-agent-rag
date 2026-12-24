import { defineConfig } from "vite";

export default defineConfig({
  build: {
    rolldownOptions: {
      // Browser-only app. React server component directives have no effect here.
      checks: { moduleLevelDirective: false },
      output: {
        codeSplitting: {
          groups: [{ name: "assistant", test: /node_modules[\\/]@assistant-ui[\\/]/ }],
        },
      },
    },
  },
});
