// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/bsdf.h>
#include <pbrt/interaction.h>
#include <pbrt/pbrt.h>
#include <pbrt/util/scattering.h>
#include <pbrt/util/vecmath.h>

using namespace pbrt;

// The differential rays returned for specular transmission should match, to
// first order, the refraction of slightly offset incident rays.
// (https://github.com/mmp/pbrt-v4/issues/554)
TEST(SurfaceInteraction, SpecularTransmissionDifferentials) {
    const Float eta = 1.5, delta = 1e-3;
    Normal3f n(0, 0, 1), dndu(0.5, 0.1, 0), dndv(-0.2, 0.4, 0);

    // Rays that are entering and leaving the medium, respectively
    for (Vector3f wo : {Vector3f(0.5, 0.3, 1), Vector3f(0.3, 0.2, -1)}) {
        wo = Normalize(wo);
        Vector3f wi;
        Float etap;
        ASSERT_TRUE(Refract(wo, n, eta, &etap, &wi));

        SurfaceInteraction intr(Point3fi(Point3f(0, 0, 0)), Point2f(0, 0), wo,
                                Vector3f(1, 0, 0), Vector3f(0, 1, 0), dndu, dndv, 0,
                                false);
        intr.dudx = delta;
        intr.dvdy = delta;

        // Offset incident directions and normals for the adjacent pixels
        Vector3f wox = Normalize(wo + Vector3f(delta, -delta, 0));
        Vector3f woy = Normalize(wo + Vector3f(-delta, 2 * delta, 0));
        Normal3f nx = Normalize(n + delta * dndu);
        Normal3f ny = Normalize(n + delta * dndv);

        RayDifferential ray(Point3f(wo), -wo);
        ray.hasDifferentials = true;
        ray.rxOrigin = ray.ryOrigin = ray.o;
        ray.rxDirection = -wox;
        ray.ryDirection = -woy;

        RayDifferential rd =
            intr.SpawnRay(ray, BSDF(), wi, BxDFFlags::SpecularTransmission, etap);
        ASSERT_TRUE(rd.hasDifferentials);

        Vector3f wix, wiy;
        ASSERT_TRUE(Refract(wox, nx, eta, nullptr, &wix));
        ASSERT_TRUE(Refract(woy, ny, eta, nullptr, &wiy));
        EXPECT_LT(Length(rd.rxDirection - wix), 1e-5) << "wo = " << wo;
        EXPECT_LT(Length(rd.ryDirection - wiy), 1e-5) << "wo = " << wo;
    }
}
