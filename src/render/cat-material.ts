/**
 * A diffuse, vertex-coloured material with three fixed lights.
 *
 * rmsl's stock `MeshLambertMaterial` does not read a per-vertex colour, and the
 * geometry here deliberately carries a `normal` attribute, so a small node
 * material is the clear way to draw it.
 */
import {
  float,
  select,
  vec3,
  vec4,
  type Node,
} from "@random-mesh/rmsl";
import {
  NodeMaterial,
  Side,
  type Builder,
  type Scene,
} from "@random-mesh/rmsl/scene";

const KEY = {
  direction: [0.51, 0.79, 0.56] as const,
  colour: [1.0, 0.97, 0.92] as const,
  power: 1.45,
};
const FILL = {
  direction: [-0.78, 0.21, -0.58] as const,
  colour: [0.62, 0.72, 1.0] as const,
  power: 0.55,
};
const AMBIENT = [0.28, 0.3, 0.36] as const;

export class CatMaterial extends NodeMaterial {
  /** 1 draws the field's colour, 0 draws a neutral clay. */
  useColour = 1;
  private colourMix: Node<"float"> | undefined;

  constructor() {
    super();
    this.side = Side.DoubleSide;
  }

  protected override setup(b: Builder, _scene: Scene): void {
    void b.varying("vColour", "vec3");
    this.colourMix = b.materialUniform(
      "colourMix",
      "float",
      () => this.useColour,
    );
  }

  protected override buildVertexBody(b: Builder): Node<"vec4"> {
    const normal = b.attribute("normal", "vec3");
    const colour = b.attribute("colour", "vec3");
    b.normalWorld.assign(b.normalMatrix.mul(normal).normalize());
    b.varying("vColour", "vec3").assign(colour);
    const world = b.modelMatrix.mul(vec4(b.position, float(1)));
    b.positionWorld.assign(world.xyz);
    return b.projectionMatrix.mul(b.viewMatrix.mul(world));
  }

  protected override buildFragmentBody(b: Builder): Node<"vec4"> {
    const normal = b.normalWorld.normalize().toVar();
    const colour = b.varying("vColour", "vec3").toVar();
    const clay = vec3(0.72, 0.67, 0.6);
    if (this.colourMix !== undefined) {
      colour.assign(
        colour.mul(this.colourMix).add(clay.mul(this.colourMix.oneMinus())),
      );
    }

    const facing = normal.dot(b.cameraPosition.sub(b.positionWorld).normalize());
    normal.mulAssign(select(facing.lessThan(float(0)), float(-1), float(1)));

    const lambert = (
      direction: readonly number[],
      colour: readonly number[],
      power: number,
    ): Node<"vec3"> =>
      vec3(colour[0], colour[1], colour[2])
        .mul(normal.dot(vec3(direction[0], direction[1], direction[2]).normalize()).max(float(0)))
        .mul(float(power));

    const lit = lambert(KEY.direction, KEY.colour, KEY.power)
      .add(lambert(FILL.direction, FILL.colour, FILL.power))
      .add(vec3(AMBIENT[0], AMBIENT[1], AMBIENT[2]));

    return vec4(colour.mul(lit), float(1));
  }
}
