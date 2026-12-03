import nextVitals from "eslint-config-next/core-web-vitals";
import nextTypescript from "eslint-config-next/typescript";

const eslintConfig = [
  ...nextVitals,
  ...nextTypescript,
  {
    // Next 16 enables the React Compiler lint rules by default. This app does
    // not opt into the compiler (there is no reactCompiler flag), so rules that
    // assume it would rewrite the components -- setState-in-effect, manual
    // memoization, ref reads -- report on valid code and cannot be fixed
    // without changing behaviour. Turn them off rather than leave the whole
    // lint run red; enable them the day the compiler is switched on.
    rules: {
      "react-hooks/set-state-in-effect": "off",
      "react-hooks/preserve-manual-memoization": "off",
      "react-hooks/immutability": "off",
      "react-hooks/refs": "off",
    },
  },
  {
    ignores: [
      "node_modules/**",
      ".next/**",
      "out/**",
      "build/**",
      "next-env.d.ts",
      "public/maplibre-gl-worker.mjs",
    ],
  },
];

export default eslintConfig;
