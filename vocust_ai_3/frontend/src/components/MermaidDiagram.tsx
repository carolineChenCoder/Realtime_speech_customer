import { Alert, Spin } from "antd";
import { useEffect, useMemo, useState } from "react";

interface MermaidDiagramProps {
  chart: string;
}

let mermaidSequence = 0;
let mermaidScriptPromise: Promise<void> | null = null;

type MermaidRenderResult = {
  svg: string;
};

type MermaidLike = {
  initialize: (config: Record<string, unknown>) => void;
  render: (id: string, text: string) => Promise<MermaidRenderResult>;
};

declare global {
  interface Window {
    mermaid?: MermaidLike;
  }
}

function ensureMermaidLoaded() {
  if (window.mermaid) {
    return Promise.resolve();
  }

  if (mermaidScriptPromise) {
    return mermaidScriptPromise;
  }

  mermaidScriptPromise = new Promise<void>((resolve, reject) => {
    const existingScript = document.querySelector<HTMLScriptElement>(
      'script[data-vocust-mermaid="true"]'
    );
    if (existingScript) {
      if (window.mermaid) {
        resolve();
        return;
      }
      existingScript.addEventListener("load", () => resolve(), { once: true });
      existingScript.addEventListener(
        "error",
        () => reject(new Error("Mermaid 脚本加载失败")),
        { once: true }
      );
      return;
    }

    const script = document.createElement("script");
    script.src = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js";
    script.async = true;
    script.dataset.vocustMermaid = "true";
    script.addEventListener("load", () => resolve(), { once: true });
    script.addEventListener(
      "error",
      () => reject(new Error("Mermaid 脚本加载失败，请检查网络连接")),
      { once: true }
    );
    document.head.appendChild(script);
  });

  return mermaidScriptPromise;
}

export function MermaidDiagram({ chart }: MermaidDiagramProps) {
  const [svgMarkup, setSvgMarkup] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isRendering, setIsRendering] = useState(true);

  const renderId = useMemo(() => {
    mermaidSequence += 1;
    return `vocust-mermaid-${mermaidSequence}`;
  }, [chart]);

  useEffect(() => {
    let active = true;
    setIsRendering(true);
    setErrorMessage(null);
    setSvgMarkup(null);

    async function renderChart() {
      try {
        await ensureMermaidLoaded();
        const mermaid = window.mermaid;
        if (!mermaid) {
          throw new Error("Mermaid 初始化失败");
        }
        mermaid.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          theme: "default",
          fontFamily: "PingFang SC, Microsoft YaHei, sans-serif",
          flowchart: {
            useMaxWidth: true,
            htmlLabels: true,
            curve: "basis",
          },
        });

        const { svg } = await mermaid.render(renderId, chart);
        if (!active) {
          return;
        }
        setSvgMarkup(svg);
      } catch (error) {
        if (!active) {
          return;
        }
        setErrorMessage(error instanceof Error ? error.message : "流程图渲染失败");
      } finally {
        if (active) {
          setIsRendering(false);
        }
      }
    }

    void renderChart();

    return () => {
      active = false;
    };
  }, [chart, renderId]);

  if (isRendering) {
    return (
      <div className="mermaid-shell">
        <Spin tip="正在渲染系统流程图..." />
      </div>
    );
  }

  if (errorMessage) {
    return (
      <Alert
        type="error"
        showIcon
        message="流程图渲染失败"
        description={errorMessage}
      />
    );
  }

  return (
    <div className="mermaid-shell">
      <div className="mermaid-svg-scroll">
        <div
          className="mermaid-svg-canvas"
          dangerouslySetInnerHTML={{ __html: svgMarkup ?? "" }}
        />
      </div>
    </div>
  );
}
