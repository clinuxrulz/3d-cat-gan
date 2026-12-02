import {
  BufferAttribute,
  BufferGeometry,
  Group,
  Mesh,
} from "@random-mesh/rmsl/scene";
import type { MarchingCubesResult } from "../meshing/marching-cubes";
import { CatMaterial } from "./cat-material";

export interface CatView {
  readonly group: Group;
  readonly material: CatMaterial;
  readonly install: (mesh: MarchingCubesResult | undefined) => void;
  readonly dispose: () => void;
}

export const createCatView = (): CatView => {
  const group = new Group();
  const material = new CatMaterial();
  let mesh: Mesh | undefined;
  let geometry: BufferGeometry | undefined;

  const release = (): void => {
    if (mesh !== undefined) group.remove(mesh);
    geometry?.dispose();
    mesh = undefined;
    geometry = undefined;
  };

  return {
    group,
    material,
    install: (result) => {
      release();
      if (result === undefined || result.vertexCount === 0) return;
      geometry = new BufferGeometry();
      geometry.setAttribute(
        "position",
        new BufferAttribute(result.positions, 3, false, "vertex"),
      );
      geometry.setAttribute(
        "normal",
        new BufferAttribute(result.normals, 3, false, "vertex"),
      );
      geometry.setAttribute(
        "colour",
        new BufferAttribute(result.colours, 3, false, "vertex"),
      );
      geometry.setIndex(new BufferAttribute(result.indices, 1));
      mesh = new Mesh(geometry, material);
      group.add(mesh);
    },
    dispose: () => {
      release();
      group.clear();
    },
  };
};
