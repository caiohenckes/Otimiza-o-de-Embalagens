"use client";

import Image from "next/image";
import { useEffect, useRef, useState } from "react";

type DayNightSpotlightProps = {
  baseSrc: string;
  revealSrc: string;
  baseAlt: string;
  width: number;
  height: number;
  radius?: number;
};

export function DayNightSpotlight({
  baseSrc,
  revealSrc,
  baseAlt,
  width,
  height,
  radius = 260,
}: DayNightSpotlightProps) {
  const revealLayerRef = useRef<HTMLDivElement | null>(null);
  const glowLayerRef = useRef<HTMLDivElement | null>(null);

  const [isActive, setIsActive] = useState(false);

  const targetRef = useRef({ x: -999, y: -999 });
  const currentRef = useRef({ x: -999, y: -999 });
  const activeRef = useRef(false);
  const rafIdRef = useRef<number | null>(null);
  const reducedMotionRef = useRef(false);

  useEffect(() => {
    const mediaQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    reducedMotionRef.current = mediaQuery.matches;

    const handleMotionChange = (event: MediaQueryListEvent) => {
      reducedMotionRef.current = event.matches;
    };

    const applyCoordinates = (x: number, y: number) => {
      const xPx = `${x.toFixed(2)}px`;
      const yPx = `${y.toFixed(2)}px`;

      if (revealLayerRef.current) {
        revealLayerRef.current.style.setProperty("--spot-x", xPx);
        revealLayerRef.current.style.setProperty("--spot-y", yPx);
      }
      if (glowLayerRef.current) {
        glowLayerRef.current.style.setProperty("--spot-x", xPx);
        glowLayerRef.current.style.setProperty("--spot-y", yPx);
      }
    };

    const stopLoop = () => {
      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };

    const startLoop = () => {
      if (rafIdRef.current !== null) return;

      const tick = () => {
        const lerp = reducedMotionRef.current ? 1 : 0.16;
        const dx = targetRef.current.x - currentRef.current.x;
        const dy = targetRef.current.y - currentRef.current.y;

        currentRef.current.x += dx * lerp;
        currentRef.current.y += dy * lerp;

        applyCoordinates(currentRef.current.x, currentRef.current.y);

        const isSettled = Math.abs(dx) < 0.15 && Math.abs(dy) < 0.15;
        if (activeRef.current || !isSettled) {
          rafIdRef.current = requestAnimationFrame(tick);
        } else {
          rafIdRef.current = null;
        }
      };

      rafIdRef.current = requestAnimationFrame(tick);
    };

    const handlePointerMove = (event: PointerEvent) => {
      const x = event.clientX;
      const y = event.clientY;
      targetRef.current = { x, y };

      if (!activeRef.current) {
        activeRef.current = true;
        currentRef.current = { x, y };
        applyCoordinates(x, y);
        setIsActive(true);
      }

      startLoop();
    };

    const hideSpotlight = () => {
      if (!activeRef.current) return;
      activeRef.current = false;
      setIsActive(false);
      stopLoop();
    };

    const handleMouseOut = (event: MouseEvent) => {
      if (!event.relatedTarget) {
        hideSpotlight();
      }
    };

    mediaQuery.addEventListener("change", handleMotionChange);
    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", hideSpotlight);
    window.addEventListener("mouseout", handleMouseOut);
    window.addEventListener("blur", hideSpotlight);

    return () => {
      mediaQuery.removeEventListener("change", handleMotionChange);
      window.removeEventListener("pointermove", handlePointerMove);
      document.documentElement.removeEventListener(
        "pointerleave",
        hideSpotlight,
      );
      window.removeEventListener("mouseout", handleMouseOut);
      window.removeEventListener("blur", hideSpotlight);
      stopLoop();
    };
  }, []);

  const maskRadiusStyle = {
    "--spot-r": `${radius}px`,
  } as React.CSSProperties;

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 h-screen w-screen overflow-hidden select-none"
    >
      {/* BASE_IMAGE: Daytime logistics warehouse scene */}
      <Image
        src={baseSrc}
        alt={baseAlt}
        width={width}
        height={height}
        priority
        unoptimized
        draggable={false}
        className="absolute inset-0 h-full w-full object-cover object-center"
      />

      {/* REVEAL_IMAGE: Nighttime logistics warehouse scene revealed via radial spotlight mask */}
      <div
        ref={revealLayerRef}
        style={maskRadiusStyle}
        className={`spotlight-reveal-layer pointer-events-none absolute inset-0 z-10 transition-opacity duration-300 ease-out ${
          isActive ? "opacity-100" : "opacity-0"
        }`}
      >
        <Image
          src={revealSrc}
          alt=""
          width={width}
          height={height}
          priority
          unoptimized
          draggable={false}
          className="absolute inset-0 h-full w-full object-cover object-center"
        />
      </div>

      {/* Soft feathered edge glow following cursor */}
      <div
        ref={glowLayerRef}
        style={maskRadiusStyle}
        className={`spotlight-edge-glow pointer-events-none absolute inset-0 z-20 transition-opacity duration-300 ease-out ${
          isActive ? "opacity-100" : "opacity-0"
        }`}
      />

      {/* Subtle translucent contrast & vignette layer for crisp text readability */}
      <div className="pointer-events-none absolute inset-0 z-30 bg-black/35 bg-gradient-to-b from-black/45 via-black/25 to-black/55" />
    </div>
  );
}
