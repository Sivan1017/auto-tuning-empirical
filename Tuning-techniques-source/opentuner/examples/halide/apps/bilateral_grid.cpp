#include "Halide.h"
#include <stdio.h>

using namespace Halide;

int main(int argc, char **argv) {

    ImageParam input(Float(32), 2);
    float r_sigma = 0.1;
    int s_sigma = 4;
    Var x("x"), y("y"), z("z"), c("c");

    Func clamped("clamped");
    clamped(x, y) = input(clamp(x, 0, input.width()-1),
                          clamp(y, 0, input.height()-1));

    RDom r(0, s_sigma, 0, s_sigma);
    Expr val = clamped(x * s_sigma + r.x - s_sigma/2, y * s_sigma + r.y - s_sigma/2);
    val = clamp(val, 0.0f, 1.0f);
    Expr zi = cast<int>(val * (1.0f/r_sigma) + 0.5f);
    Func grid("grid"), histogram("histogram");
    histogram(x, y, zi, c) += select(c == 0, val, 1.0f);

    grid(x, y, z, c) = histogram(x, y, z, c);

    Func blurx("blurx"), blury("blury"), blurz("blurz");
    blurx(x, y, z, _) = grid(x-2, y, z, _) + grid(x-1, y, z, _)*4 + grid(x, y, z, _)*6 + grid(x+1, y, z, _)*4 + grid(x+2, y, z, _);
    blury(x, y, z, _) = blurx(x, y-2, z, _) + blurx(x, y-1, z, _)*4 + blurx(x, y, z, _)*6 + blurx(x, y+1, z, _)*4 + blurx(x, y+2, z, _);
    blurz(x, y, z, _) = blury(x, y, z-2, _) + blury(x, y, z-1, _)*4 + blury(x, y, z, _)*6 + blury(x, y, z+1, _)*4 + blury(x, y, z+2, _);

    val = clamp(clamped(x, y), 0.0f, 1.0f);
    Expr zv = val * (1.0f/r_sigma);
    zi = cast<int>(zv);
    Expr zf = zv - zi;
    Expr xf = cast<float>(x % s_sigma) / s_sigma;
    Expr yf = cast<float>(y % s_sigma) / s_sigma;
    Expr xi = x/s_sigma;
    Expr yi = y/s_sigma;
    Func interpolated("interpolated");
    interpolated(x, y, _) =
        lerp(lerp(lerp(blurz(xi, yi, zi, _), blurz(xi+1, yi, zi, _), xf),
                  lerp(blurz(xi, yi+1, zi, _), blurz(xi+1, yi+1, zi, _), xf), yf),
             lerp(lerp(blurz(xi, yi, zi+1, _), blurz(xi+1, yi, zi+1, _), xf),
                  lerp(blurz(xi, yi+1, zi+1, _), blurz(xi+1, yi+1, zi+1, _), xf), yf), zf);

    Func bilateral_grid("bilateral_grid");
    bilateral_grid(x, y) = interpolated(x, y, 0)/interpolated(x, y, 1);

    AUTOTUNE_HOOK(bilateral_grid);

    char *target = getenv("HL_TARGET");
    if (target && std::string(target) == "ptx") {

        grid.compute_root().reorder(z, c, x, y).cuda_tile(x, y, 8, 8);

        histogram.store_at(grid, Var("blockidx")).compute_at(grid, Var("threadidx"));

        blurx.compute_root().cuda_tile(x, y, z, 16, 16, 1);
        blury.compute_root().cuda_tile(x, y, z, 16, 16, 1);
        blurz.compute_root().cuda_tile(x, y, z, 8, 8, 4);
        bilateral_grid.compute_root().cuda_tile(x, y, s_sigma, s_sigma);
    } else {

        grid.compute_root().reorder(c, z, x, y).parallel(y);
        histogram.compute_at(grid, x).unroll(c);
        blurx.compute_root().parallel(z).vectorize(x, 4);
        blury.compute_root().parallel(z).vectorize(x, 4);
        blurz.compute_root().parallel(z).vectorize(x, 4);
        bilateral_grid.compute_root().parallel(y).vectorize(x, 4);
    }

    BASELINE_HOOK(bilateral_grid);


    return 0;
}
