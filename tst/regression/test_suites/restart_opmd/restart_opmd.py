# ========================================================================================
# Parthenon performance portable AMR framework
# Copyright(C) 2024-2026 The Parthenon collaboration
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================

# Modules
import sys
import utils.test_case
import numpy as np

# To prevent littering up imported folders with .pyc files or __pycache_ folder
sys.dont_write_bytecode = True


# Compare one AMR run with restarts through HDF5 and through both openPMD layouts.
class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        # enable coverage testing on pass where restart
        # files are both read and written
        parameters.coverage_status = "both"

        # run baseline (to the very end)
        if step == 1:
            parameters.driver_cmd_line_args = ["parthenon/job/problem_id=gold"]
        # restart from an early openpmd snapshot (and change type to HDF5)
        elif step == 2:
            parameters.driver_cmd_line_args = [
                "-r",
                "gold.out1.00001.bp",
                "parthenon/output1/file_type=rst",
                "-i",
                f"{parameters.parthenon_path}/tst/regression/test_suites/restart_opmd/parthinput_override.restart",
            ]
        # restart from an hdf5 snapshot produced from the restarted opmd one and switch back to opmd
        elif step == 3:
            parameters.driver_cmd_line_args = [
                "-r",
                "silver.out1.00002.rhdf",
                "parthenon/output1/file_type=openpmd",
                "parthenon/job/problem_id=bronze",
            ]
        elif step in (4, 5):
            source = "gold.out2.00001.bp" if step == 4 else "gold.out1.00001.bp"
            name = "from_v2" if step == 4 else "from_v3"
            parameters.driver_cmd_line_args = [
                "-r",
                source,
                f"parthenon/job/problem_id={name}",
            ]
            if step == 5:
                parameters.driver_cmd_line_args.append(
                    "Advection/test_output_mass_si=6.0"
                )

        return parameters

    def Analyse(self, parameters):
        try:
            import openpmd_api as opmd
        except ModuleNotFoundError:
            print("Couldn't find required openpmd_api module to compare test results.")
            return False
        success = True

        def compare_attributes(series_a, series_b):
            skip_attributes = [
                "iterationFormat",  # Stores the file name format. Expected to differ.
                "WallTime",
                "InputFile",  # Is updated during runtime, e.g., startime and thus differs
                "date",
            ]
            all_equal = True
            for attr in series_a.attributes:
                if series_b.contains_attribute(attr):
                    attr_a = series_a.get_attribute(attr)
                    attr_b = series_b.get_attribute(attr)
                    if attr not in skip_attributes and attr_a != attr_b:
                        print(
                            f"Mismatch in attribute '{attr}'. "
                            f"'{attr_a}' versus '{attr_b}'\n"
                        )
                        all_equal = False
                else:
                    print(f"Missing attribute '{attr}' in second file.")
                    all_equal = False
            return all_equal

        # need series in order to flush
        def compare_data(it_a, it_b, series_a, series_b):
            all_equal = True
            for mesh_name, mesh_a in it_a.meshes.items():
                if mesh_name not in it_b.meshes:
                    print(f"Missing mesh '{mesh_name}' in second file.")
                    all_equal = False
                    continue
                mesh_b = it_b.meshes[mesh_name]

                for comp_name, comp_a in mesh_a.items():
                    if comp_name not in mesh_b:
                        print(
                            f"Missing component '{comp_name}' in mesh '{mesh_name}' of second file."
                        )
                        all_equal = False
                        continue
                    comp_b = mesh_b[comp_name]

                    if comp_a.shape != comp_b.shape:
                        print(
                            f"Mismatch is mech record component shapes of "
                            " compontent '{comp_name}' in mesh '{mesh_name}': "
                            f"{comp_a.shape} versus {comp_b.shape}\n"
                        )
                        all_equal = False
                        continue

                    # Given that the shapes are guaranteed to match (follow the check above)
                    # we can load chunks from both files.
                    # Note that we have to go over chunks as data might be sparse on disk so
                    # loading the entire record will contain garbage in sparse places.
                    data_a = np.empty(comp_a.shape)
                    data_a[:] = np.nan
                    data_b = np.copy(data_a)
                    for chunk in comp_a.available_chunks():
                        # Following OpenPMD-viewer `chunk_to_slice` here
                        # https://github.com/openPMD/openPMD-viewer/blob/6eccb608893d2c9b8d158d950c3f0451898a80f6/openpmd_viewer/openpmd_timeseries/data_reader/io_reader/utilities.py#L14
                        stops = [a + b for a, b in zip(chunk.offset, chunk.extent)]
                        indices_per_dim = zip(chunk.offset, stops)
                        sl = tuple(
                            map(lambda s: slice(s[0], s[1], None), indices_per_dim)
                        )

                        tmp = comp_a[sl]
                        series_a.flush()
                        data_a[sl] = tmp

                        tmp = comp_b[sl]
                        series_b.flush()
                        data_b[sl] = tmp

                    try:
                        np.testing.assert_array_max_ulp(data_a, data_b)
                    except AssertionError as err:
                        print(
                            f"Data of component '{comp_name}' in mesh '{mesh_name}' does not match:\n"
                            f"{err}\n"
                        )
                        all_equal = False
                        continue

            return all_equal

        def compare_files(idx_it, name_a, name_b):
            all_good = True
            series_gold = opmd.Series(f"{name_a}.out1.%T.bp/", opmd.Access.read_only)
            series_silver = opmd.Series(f"{name_b}.out1.%T.bp/", opmd.Access.read_only)

            # PG: yes, this is inefficient but keeps the logic simple
            all_good &= compare_attributes(series_gold, series_silver)
            all_good &= compare_attributes(series_silver, series_gold)

            it_gold = series_gold.iterations[idx_it]
            it_silver = series_silver.iterations[idx_it]
            all_good &= compare_attributes(it_gold, it_silver)
            all_good &= compare_attributes(it_silver, it_gold)

            all_good &= compare_data(it_silver, it_gold, series_silver, series_gold)
            all_good &= compare_data(it_gold, it_silver, series_gold, series_silver)

            return all_good

        # compare snaps between initial run and the one restarted twice (once hdf5 and opmd)
        success &= compare_files(3, "gold", "bronze")
        success &= compare_files(4, "gold", "bronze")
        success &= compare_files(4, "gold", "from_v2")
        success &= compare_files(4, "gold", "from_v3")

        # Both layouts advertise openPMD 1.1. Compare their raw chunks using
        # the logical component names of this test's packed advected field.
        v3 = opmd.Series("gold.out1.%T.bp", opmd.Access.read_only)
        v2 = opmd.Series("gold.out2.%T.bp", opmd.Access.read_only)
        try:
            assert v3.openPMD == v2.openPMD == "1.1.0"
            modern, legacy = v3.iterations[4], v2.iterations[4]
            assert modern.get_attribute("OutputFormatVersion") == 3
            assert legacy.get_attribute("OutputFormatVersion") == 2
            assert modern.time_unit_SI == 4.0
            matched = set()
            for name, record in legacy.meshes.items():
                field, level = name.rsplit("_lvl", 1)
                for component, old in record.items():
                    path = f"{field}_{component}"
                    if level != "0":
                        path += f"_lvl{level}"
                    matched.add(path)
                    new = modern.meshes[path][opmd.Mesh_Record_Component.SCALAR]
                    assert new.shape == old.shape
                    assert old.unit_SI == 1.0
                    if component == "0_0":
                        assert list(modern.meshes[path].unit_dimension) == [
                            -3,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ]
                        assert new.unit_SI == 3.0 / 8.0
                    else:
                        assert new.unit_SI == 1.0
                    assert modern.meshes[path].grid_unit_SI == 2.0
                    for chunk in old.available_chunks():
                        a = old.load_chunk(chunk.offset, chunk.extent)
                        b = new.load_chunk(chunk.offset, chunk.extent)
                        v2.flush()
                        v3.flush()
                        np.testing.assert_array_equal(a, b)
            assert matched == set(modern.meshes)
        finally:
            v2.close()
            v3.close()

        restarted = opmd.Series("from_v3.out1.%T.bp", opmd.Access.read_only)
        try:
            for name, record in restarted.iterations[4].meshes.items():
                if name.startswith("advected_0_0"):
                    assert (
                        record[opmd.Mesh_Record_Component.SCALAR].unit_SI == 6.0 / 8.0
                    )
        finally:
            restarted.close()

        return success
