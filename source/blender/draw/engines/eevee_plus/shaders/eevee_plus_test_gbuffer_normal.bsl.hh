/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_plus_gbuffer_write.bsl.hh"
#include "gpu_shader_test_lib.bsl.hh"

eevee_plus_gbuffer::InputClosures gbuffer_new()
{
  eevee_plus_gbuffer::InputClosures data;
  data.closure[0].type = CLOSURE_NONE_ID;
  data.closure[0].weight = 0.0f;
  data.closure[1].type = CLOSURE_NONE_ID;
  data.closure[1].weight = 0.0f;
  data.closure[2].type = CLOSURE_NONE_ID;
  data.closure[2].weight = 0.0f;
  return data;
}

[[compute, local_size(1)]]
void eevee_plus_test_gbuffer_normal_main([[resource_table]] const ShaderTestOutput & /*srt*/,
                                    [[resource_table]] const eevee_plus_gbuffer::PackParameters &param)
{
  float3 Ng = float3(1.0f, 0.0f, 0.0f);
  float3 N = Ng;
  Thickness thickness = Thickness::from(0.2f, ThicknessMode::Slab);

  ClosureUndetermined cl1 = closure_new(CLOSURE_BSDF_DIFFUSE_ID);
  cl1.weight = 1.0f;
  cl1.color = float3(1);
  cl1.N = normalize(float3(0.2f, 0.1f, 0.3f));

  ClosureUndetermined cl2 = closure_new(CLOSURE_BSDF_DIFFUSE_ID);
  cl2.weight = 1.0f;
  cl2.color = float3(1);
  cl2.N = normalize(float3(0.1f, 0.2f, 0.3f));

  ClosureUndetermined cl3 = closure_new(CLOSURE_BSDF_DIFFUSE_ID);
  cl3.weight = 1.0f;
  cl3.color = float3(1);
  cl3.N = normalize(float3(0.3f, 0.2f, 0.1f));

  ClosureUndetermined cl_none = closure_new(CLOSURE_NONE_ID);
  cl_none.weight = 1.0f;
  cl_none.color = float3(1);
  cl_none.N = normalize(float3(0.0f, 0.0f, 1.0f));

  TEST(eevee_plus_gbuffer, NormalReuseDoubleFirst)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl1;
    data_in.closure[1] = cl1;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), 0u);
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(0, 0, 1))));
    EXPECT_EQ(header.closure_len(), 2);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_EQ(header.tangent_space_id(1), 0u);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[0]), 1e-5f);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[1]), 1e-5f);
  }

  TEST(eevee_plus_gbuffer, NormalReuseDoubleNone)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl1;
    data_in.closure[1] = cl2;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), uint(NORMAL_DATA_1));
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(0, 0, 1))));
    EXPECT_EQ(header.closure_len(), 2);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_EQ(header.tangent_space_id(1), 1u);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[0]), 1e-5f);
    EXPECT_NEAR(cl2.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[1]), 1e-5f);
  }

  TEST(eevee_plus_gbuffer, NormalReuseTripleFirst)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl1;
    data_in.closure[1] = cl2;
    data_in.closure[2] = cl2;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), uint(NORMAL_DATA_1 | CLOSURE_DATA_2));
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(0, 0, 0))));
    EXPECT_EQ(header.closure_len(), 3);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_EQ(header.tangent_space_id(1), 1u);
    EXPECT_EQ(header.tangent_space_id(2), 1u);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[0]), 1e-5f);
    EXPECT_NEAR(cl2.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[1]), 1e-5f);
  }

  TEST(eevee_plus_gbuffer, NormalReuseTripleSecond)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl2;
    data_in.closure[1] = cl1;
    data_in.closure[2] = cl2;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), uint(NORMAL_DATA_1 | CLOSURE_DATA_2));
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(0, 0, 0))));
    EXPECT_EQ(header.closure_len(), 3);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_EQ(header.tangent_space_id(1), 1u);
    EXPECT_EQ(header.tangent_space_id(2), 0u);
    EXPECT_NEAR(cl2.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[0]), 1e-5f);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[1]), 1e-5f);
  }

  TEST(eevee_plus_gbuffer, NormalReuseTripleThird)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl2;
    data_in.closure[1] = cl2;
    data_in.closure[2] = cl1;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), uint(NORMAL_DATA_2 | CLOSURE_DATA_2));
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(0, 0, 0))));
    EXPECT_EQ(header.closure_len(), 3);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_EQ(header.tangent_space_id(1), 0u);
    EXPECT_EQ(header.tangent_space_id(2), 2u);
    EXPECT_NEAR(cl2.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[0]), 1e-5f);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[2]), 1e-5f);
  }

  TEST(eevee_plus_gbuffer, NormalReuseTripleNone)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl1;
    data_in.closure[1] = cl2;
    data_in.closure[2] = cl3;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), uint(NORMAL_DATA_1 | NORMAL_DATA_2 | CLOSURE_DATA_2));
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(0, 0, 0))));
    EXPECT_EQ(header.closure_len(), 3);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_EQ(header.tangent_space_id(1), 1u);
    EXPECT_EQ(header.tangent_space_id(2), 2u);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[0]), 1e-5f);
    EXPECT_NEAR(cl2.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[1]), 1e-5f);
    EXPECT_NEAR(cl3.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[2]), 1e-5f);
  }

  TEST(eevee_plus_gbuffer, NormalReuseSingleHole)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl1;
    data_in.closure[1] = cl_none;
    data_in.closure[2] = cl3;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), uint(NORMAL_DATA_1));
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(0, 1, 0))));
    EXPECT_EQ(header.closure_len(), 2);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_EQ(header.tangent_space_id(1), 1u);
    EXPECT_NEAR(cl1.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[0]), 1e-5f);
    EXPECT_NEAR(cl3.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[1]), 1e-5f);
  }

  TEST(eevee_plus_gbuffer, NormalReuseDoubleHole)
  {
    eevee_plus_gbuffer::InputClosures data_in = gbuffer_new();
    data_in.closure[0] = cl_none;
    data_in.closure[1] = cl_none;
    data_in.closure[2] = cl3;

    const eevee_plus_gbuffer::Packed data_out = eevee_plus_gbuffer::pack(param, data_in, Ng, N, thickness, false);
    const eevee_plus_gbuffer::Header header = eevee_plus_gbuffer::Header::from_data(data_out.header);

    EXPECT_EQ(uint(data_out.used_layers), uint(0));
    EXPECT_TRUE(all(equal(uint3(header.empty_bins()), uint3(1, 1, 0))));
    EXPECT_EQ(header.closure_len(), 1);
    EXPECT_EQ(header.tangent_space_id(0), 0u);
    EXPECT_NEAR(cl3.N, eevee_plus_gbuffer::normal_unpack(data_out.normal[1]), 1e-5f);
  }
}

PipelineCompute eevee_plus_test_gbuffer_normal(eevee_plus_test_gbuffer_normal_main,
                                          eevee_plus_gbuffer::PackParameters{
                                              .gbuffer_has_reflection = true,
                                              .gbuffer_has_refraction = true,
                                              .gbuffer_has_subsurface = true,
                                              .gbuffer_has_translucent = true,
                                              .gbuffer_reflection_colorless = false,
                                              .gbuffer_refraction_colorless = false,
                                              .gbuffer_layer_max = 3,
                                              .gbuffer_simple_layout = false,
                                          });
