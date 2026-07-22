/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup blenloader
 */

#define DNA_DEPRECATED_ALLOW

#include "DNA_ID.h"
#include "DNA_scene_types.h"

#include "BLI_listbase_iterator.hh"
#include "BLI_sys_types.hh"

#include "BKE_main.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_paint.hh"
#include "BKE_paint_types.hh"

#include "readfile.hh"

#include "versioning_common.hh"

// #include "CLG_log.h"

namespace blender {

// static CLG_LogRef LOG = {"blend.doversion"};

void do_versions_after_linking_530(FileData * /*fd*/, Main * /*bmain*/)
{
  /**
   * Always bump subversion in BKE_blender_version.h when adding versioning
   * code here, and wrap it inside a MAIN_VERSION_FILE_ATLEAST check.
   *
   * \note Keep this message at the bottom of the function.
   */
}

void blo_do_versions_530(FileData * /*fd*/, Library * /*lib*/, Main *bmain)
{
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 503, 1)) {
    for (Scene &scene : bmain->scenes) {
      VPaint *wpaint = scene.toolsettings->wpaint;
      if (wpaint && wpaint->paint.brush_asset_reference) {
        const StringRefNull old_asset_id =
            wpaint->paint.brush_asset_reference->relative_asset_identifier;
        if (wpaint->paint.brush == nullptr && old_asset_id.endswith("Paint")) {
          /* The "Paint" brush asset was renamed to "Add Weight", find it via the default instead
           * of hard-coding the new name. */
          if (std::optional<AssetWeakReference> paint_brush_asset_reference =
                  BKE_paint_brush_type_default_reference(PaintMode::Weight,
                                                         WPAINT_BRUSH_TYPE_DRAW))
          {
            BKE_paint_brush_set(bmain, &wpaint->paint, *paint_brush_asset_reference);
          }
        }
      }
    }
  }

  /* The compositor previously did not support default inputs for group nodes, but some built-in
   * nodes had the position field default type for some inputs, so node groups would gain it as a
   * default type through some operators. Later, the default inputs were supported for group nodes,
   * though position field were not supported in the compositor, so it would assert. To fix this,
   * we reset any position field default input to the default value. */
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 503, 3)) {
    FOREACH_NODETREE_BEGIN (bmain, node_tree, id) {
      if (node_tree->type == NTREE_COMPOSIT) {
        node_tree->ensure_interface_cache();
        for (bNodeTreeInterfaceSocket *input : node_tree->interface_inputs()) {
          if (input->default_input == NODE_DEFAULT_INPUT_POSITION_FIELD) {
            input->default_input = NODE_DEFAULT_INPUT_VALUE;
          }
        }
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 503, 4)) {
    for (bScreen &screen : bmain->screens) {
      for (ScrArea &area : screen.areabase) {
        for (SpaceLink &sl : area.spacedata) {
          if (sl.spacetype == SPACE_ACTION) {
            SpaceAction *saction = reinterpret_cast<SpaceAction *>(&sl);
            saction->cache_display |= TIME_CACHE_COMPOSITOR;
          }
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 503, 5)) {
    /* #Scene::eevee_plus is new, so it reads back as zeroed rather than as its DNA defaults. */
    for (Scene &scene : bmain->scenes) {
      scene.eevee_plus = dna::shallow_copy(SceneEEVEEPlus());
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 503, 6)) {
    /* Gaussian splatting settings are new, so they read back as zero. A zero
     * #SceneEEVEEPlus::gaussian_max_splat_size would cull every splat, so restore the DNA
     * defaults for the new fields on every scene. */
    for (Scene &scene : bmain->scenes) {
      scene.eevee_plus.gaussian_flag = GAUSSIAN_SPLATS_SIZE_CULL;
      scene.eevee_plus.gaussian_max_splat_size = 0.5f;
      scene.eevee_plus.gaussian_sh_degree = 3;
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 503, 7)) {
    /* Splat relighting settings are new, so they read back as zero. Zero is the correct default
     * for the blend (existing files keep rendering their captured appearance), but the base color
     * controls are multipliers and would black out the result. */
    for (Scene &scene : bmain->scenes) {
      scene.eevee_plus.gaussian_relight_blend = 0.0f;
      scene.eevee_plus.gaussian_relight_spec = 1.0f;
      scene.eevee_plus.gaussian_delight = 0.5f;
      scene.eevee_plus.gaussian_albedo_gain = 1.0f;
      scene.eevee_plus.gaussian_albedo_saturation = 1.0f;
      scene.eevee_plus.gaussian_debug_mode = GAUSSIAN_DEBUG_MODE_OFF;
      scene.eevee_plus.gaussian_specular = 0.0f;
      scene.eevee_plus.gaussian_roughness_min = 0.1f;
      scene.eevee_plus.gaussian_roughness_max = 1.0f;
      scene.eevee_plus.gaussian_shadow_threshold = 0.5f;
      scene.eevee_plus.gaussian_shadow_detail = 1.0f;
    }
  }

  /**
   * Always bump subversion in BKE_blender_version.h when adding versioning
   * code here, and wrap it inside a MAIN_VERSION_FILE_ATLEAST check.
   *
   * \note Keep this message at the bottom of the function.
   */
}

}  // namespace blender
