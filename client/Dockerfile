FROM node:26.12.1-alpine AS builder
# Next resolves the project root against the App Router directory named "app".
# Building from /app made / render the /app page; /src keeps the names distinct.
WORKDIR /src
ARG NEXT_PUBLIC_BACKEND_URL=/api
ARG NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN
ARG NEXT_PUBLIC_POSTHOG_HOST=https://us.i.posthog.com
ARG BACKEND_PROXY_TARGET=http://backend:8000
ENV NEXT_PUBLIC_BACKEND_URL=$NEXT_PUBLIC_BACKEND_URL
ENV NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN=$NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN
ENV NEXT_PUBLIC_POSTHOG_HOST=$NEXT_PUBLIC_POSTHOG_HOST
ENV BACKEND_PROXY_TARGET=$BACKEND_PROXY_TARGET
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM node:26.12.1-alpine AS runner
WORKDIR /src
ENV NODE_ENV=production
ENV PORT=3000
ENV HOSTNAME=0.0.0.0
COPY --from=builder /src/public ./public
COPY --from=builder /src/.next/standalone ./
COPY --from=builder /src/.next/static ./.next/static

EXPOSE 3000
CMD ["node", "server.js"]
