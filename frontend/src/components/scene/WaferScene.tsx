import { useEffect, useMemo, useRef } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { createWaferTexture } from './waferTexture';
import type { ControlRef } from './waferControls';

const WAFER_RADIUS = 3;
const BASE_TILT = 1.0;
const CAMERA_Z = 11;
const AUTO_SPEED = 0.1; // rad/s

/** Studio lighting: a small procedural softbox room gives silicon something to reflect, with two directional accents. */
function Studio() {
  const { gl, scene, invalidate } = useThree();
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = env;
    scene.environmentIntensity = 0.38;
    invalidate();
    return () => {
      scene.environment = null;
      env.dispose();
      pmrem.dispose();
    };
  }, [gl, scene, invalidate]);

  return (
    <>
      <directionalLight position={[4, 6, 5]} intensity={1.5} color="#eaf6f4" />
      <directionalLight position={[-6, 2, -4]} intensity={1.3} color="#55e0c1" />
      <directionalLight position={[5, 1, -5]} intensity={0.8} color="#cfe3ff" />
    </>
  );
}

interface WaferProps {
  autoRotate: boolean;
  controls: ControlRef;
}

function Wafer({ autoRotate, controls }: WaferProps) {
  const { gl, invalidate } = useThree();
  const tilt = useRef<THREE.Group>(null);
  const spin = useRef<THREE.Group>(null);
  const texture = useMemo(() => createWaferTexture(2048, Math.min(8, gl.capabilities.getMaxAnisotropy())), [gl]);

  useEffect(() => () => texture.dispose(), [texture]);
  useEffect(() => {
    controls.current.invalidate = invalidate;
    return () => { controls.current.invalidate = null; };
  }, [controls, invalidate]);

  useFrame((state, delta) => {
    const c = controls.current;
    const k = 1 - Math.exp(-delta * 4);
    if (autoRotate && !c.dragging) c.targetYaw += delta * AUTO_SPEED;
    c.yaw += (c.targetYaw - c.yaw) * k;
    c.zoom += (c.targetZoom - c.zoom) * k;

    if (spin.current) spin.current.rotation.y = c.yaw;
    if (tilt.current) {
      tilt.current.rotation.x += (BASE_TILT - c.py * 0.08 - tilt.current.rotation.x) * k;
      tilt.current.rotation.z += (c.px * 0.06 - tilt.current.rotation.z) * k;
    }
    // Aspect-aware composition: offset right on wide stages (room for the headline), centred and a touch further back on narrow ones.
    const wide = state.size.width / state.size.height > 1.25;
    if (tilt.current) tilt.current.position.x += ((wide ? 0.9 : 0) - tilt.current.position.x) * k;
    const cam = state.camera;
    cam.position.x += (c.px * 0.4 - cam.position.x) * k;
    cam.position.z = (CAMERA_Z * (wide ? 1 : 1.18)) / c.zoom;
    cam.lookAt(0, 0, 0);

    // In on-demand mode keep drawing until the view has settled.
    const settling = Math.abs(c.targetYaw - c.yaw) > 1e-3 || Math.abs(c.targetZoom - c.zoom) > 1e-3 || Math.abs(c.px * 0.4 - cam.position.x) > 1e-3 || Math.abs((wide ? 0.9 : 0) - (tilt.current?.position.x ?? 0)) > 1e-3;
    if (settling) invalidate();
  });

  return (
    <group ref={tilt} position={[0, 0, 0]} rotation={[BASE_TILT, 0, 0]}>
      <group ref={spin}>
        {/* Wafer body and bevelled edge */}
        <mesh>
          <cylinderGeometry args={[WAFER_RADIUS, WAFER_RADIUS, 0.07, 128]} />
          <meshStandardMaterial color="#0a1116" metalness={0.9} roughness={0.3} />
        </mesh>
        {/* Patterned face: one textured disc instead of thousands of meshes */}
        <mesh position={[0, 0.036, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[WAFER_RADIUS - 0.02, 128]} />
          <meshPhysicalMaterial
            map={texture}
            bumpMap={texture}
            bumpScale={1.2}
            metalness={0.85}
            roughness={0.34}
            clearcoat={0.5}
            clearcoatRoughness={0.25}
            iridescence={0.07}
            iridescenceIOR={1.35}
          />
        </mesh>
      </group>
    </group>
  );
}

export interface WaferSceneProps {
  /** Render continuously. When false the scene only draws when something changes. */
  active: boolean;
  autoRotate: boolean;
  controls: ControlRef;
  onReady?: () => void;
}

export default function WaferScene({ active, autoRotate, controls, onReady }: WaferSceneProps) {
  return (
    <Canvas
      camera={{ position: [0, 1.4, CAMERA_Z], fov: 38 }}
      dpr={[1, 1.75]}
      frameloop={active ? 'always' : 'demand'}
      gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
      style={{ touchAction: 'pan-y' }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        gl.toneMappingExposure = 1.05;
        onReady?.();
      }}
    >
      <Studio />
      <Wafer autoRotate={autoRotate} controls={controls} />
    </Canvas>
  );
}
